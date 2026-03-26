#!/usr/bin/env python3
"""
Baseline evaluation on VCTK-DEMAND test set.
Models: TaylorSENet, SP-Mamba, Deep SSM, Conv-TasNet
Metrics: PESQ, STOI, SI-SNR

Usage:
  cd /root/autodl-tmp/gtcrn
  pip install pesq pystoi datasets -q
  python3 eval_baselines.py
"""
import io, sys, math, warnings
warnings.filterwarnings('ignore')
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm

# ── dependency checks ─────────────────────────────────────────────────────────
try:
    from pesq import pesq as pesq_fn; HAS_PESQ = True
except ImportError:
    print("[WARN] pip install pesq  – PESQ skipped"); HAS_PESQ = False

try:
    from pystoi import stoi as stoi_fn; HAS_STOI = True
except ImportError:
    print("[WARN] pip install pystoi – STOI skipped"); HAS_STOI = False

try:
    import datasets
except ImportError:
    sys.exit("pip install datasets")

# ── global constants ──────────────────────────────────────────────────────────
DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SR        = 16000
N_FFT     = 512
HOP       = 256
WIN_LEN   = 512
FREQ_BIN  = N_FFT // 2 + 1   # 257
DATA_PATH = ("/root/autodl-tmp/data/audio/VoiceBank-DEMAND-16k"
             "/data/test-00000-of-00001.parquet")
MAX_SAMPLES = None   # set to e.g. 50 for a quick smoke-test

print(f"Device : {DEVICE}")
print(f"Data   : {DATA_PATH}")


# ══════════════════════════════════════════════════════════════════════════════
# helpers
# ══════════════════════════════════════════════════════════════════════════════
def make_window():
    return torch.hann_window(WIN_LEN).pow(0.5).to(DEVICE)

def wav2spec(wav, window):
    """wav (B,T) → spec (B,F,T',2)"""
    s = torch.stft(wav, N_FFT, HOP, WIN_LEN, window, return_complex=True)
    return torch.view_as_real(s)

def spec2wav(spec, window, length=None):
    """spec (B,F,T',2) → wav (B,T)"""
    c  = torch.view_as_complex(spec.float())
    kw = dict(n_fft=N_FFT, hop_length=HOP, win_length=WIN_LEN, window=window)
    if length: kw["length"] = length
    return torch.istft(c, **kw)

def si_snr(est, ref):
    """SI-SNR in dB; numpy 1-D arrays"""
    ref = ref - ref.mean(); est = est - est.mean()
    alpha = (est @ ref) / (ref @ ref + 1e-8)
    proj  = alpha * ref
    noise = est - proj
    return float(10 * np.log10((proj @ proj + 1e-8) / (noise @ noise + 1e-8)))


# ══════════════════════════════════════════════════════════════════════════════
# Model 1 – TaylorSENet
# ══════════════════════════════════════════════════════════════════════════════
class TaylorSEBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.norm1 = nn.LayerNorm(ch)
        self.q = nn.Linear(ch, ch, bias=False)
        self.k = nn.Linear(ch, ch, bias=False)
        self.v = nn.Linear(ch, ch, bias=False)
        self.proj = nn.Linear(ch, ch, bias=False)
        self.norm2 = nn.LayerNorm(ch)
        self.ffn = nn.Sequential(
            nn.Linear(ch, ch*2), nn.GELU(), nn.Linear(ch*2, ch))

    @staticmethod
    def taylor_softmax(x):
        t = 1.0 + x + 0.5 * x.pow(2)
        return t / (t.sum(-1, keepdim=True) + 1e-8)

    def forward(self, x):           # x: (B*T, F, C)
        h = self.norm1(x)
        q, k, v = self.q(h), self.k(h), self.v(h)
        a = self.taylor_softmax(q @ k.transpose(-1,-2) / math.sqrt(q.shape[-1]))
        x = x + self.proj(a @ v)
        x = x + self.ffn(self.norm2(x))
        return x

class TaylorSENet(nn.Module):
    """Taylor-attention speech enhancer.  In/out: (B,F,T,2)"""
    def __init__(self, freq_bins=FREQ_BIN, ch=64, n_blocks=4):
        super().__init__()
        self.enc = nn.Linear(2, ch)
        self.blocks = nn.ModuleList([TaylorSEBlock(ch) for _ in range(n_blocks)])
        self.dec = nn.Linear(ch, 2)

    def forward(self, spec):        # (B,F,T,2)
        B, F, T, _ = spec.shape
        x = self.enc(spec)          # (B,F,T,C)
        x = x.permute(0,2,1,3).reshape(B*T, F, -1)
        for blk in self.blocks: x = blk(x)
        x = x.reshape(B, T, F, -1).permute(0,2,1,3)
        mask = torch.tanh(self.dec(x))
        sr, si = spec[...,0], spec[...,1]
        mr, mi = mask[...,0], mask[...,1]
        return torch.stack([sr*mr - si*mi, si*mr + sr*mi], -1)


# ══════════════════════════════════════════════════════════════════════════════
# Model 2 – SP-Mamba  (Spectral-Patch + Selective State Space)
# ══════════════════════════════════════════════════════════════════════════════
class MambaBlock(nn.Module):
    def __init__(self, d, d_state=16, d_conv=4, expand=2):
        super().__init__()
        di = d * expand
        self.di, self.ds = di, d_state
        self.norm    = nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, di*2, bias=False)
        self.conv1d  = nn.Conv1d(di, di, d_conv, padding=d_conv-1, groups=di)
        self.x_proj  = nn.Linear(di, d_state*2 + di, bias=False)
        self.dt_proj = nn.Linear(di, di)
        self.out_proj= nn.Linear(di, d, bias=False)
        A = torch.arange(1, d_state+1, dtype=torch.float).repeat(di, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D     = nn.Parameter(torch.ones(di))

    def forward(self, x):           # (B,L,d)
        res = x; x = self.norm(x)
        B, L, _ = x.shape
        xz = self.in_proj(x).transpose(1,2)        # (B,2*di,L)
        xi, z = xz.chunk(2, dim=1)
        xi = F.silu(self.conv1d(xi)[...,:L]).transpose(1,2)
        z  = z.transpose(1,2)
        tmp = self.x_proj(xi)
        Bm, Cm = tmp[...,:self.ds], tmp[...,self.ds:2*self.ds]
        dt = F.softplus(self.dt_proj(tmp[...,2*self.ds:]))
        A  = -torch.exp(self.A_log.float())
        dA = torch.einsum('bld,dn->bldn', dt, A)
        h  = torch.einsum('bld,bln,bld->bldn', dt, Bm, xi) * torch.exp(torch.cumsum(dA,1))
        y  = torch.einsum('bldn,bln->bld', h, Cm) + xi * self.D
        return self.out_proj(y * F.silu(z)) + res

class SPMamba(nn.Module):
    """SP-Mamba: Spectral-Patch Mamba.  In/out: (B,F,T,2)"""
    def __init__(self, freq_bins=FREQ_BIN, patch=16, d=64, n_layers=4):
        super().__init__()
        self.patch = patch
        self.np    = math.ceil(freq_bins / patch)
        self.total = self.np * patch
        self.freq_bins = freq_bins
        self.enc   = nn.Linear(patch*2, d)
        self.layers= nn.ModuleList([MambaBlock(d) for _ in range(n_layers)])
        self.dec   = nn.Linear(d, patch*2)

    def forward(self, spec):        # (B,F,T,2)
        B, F, T, _ = spec.shape
        # pad freq
        if F < self.total:
            spec = torch.cat([spec, spec.new_zeros(B, self.total-F, T, 2)], 1)
        # patchify: (B, np, T, patch*2)
        s = spec[:,:self.total].reshape(B, self.np, self.patch, T, 2)
        s = s.permute(0,1,3,2,4).reshape(B, self.np, T, self.patch*2)
        x = self.enc(s)             # (B, np, T, d)
        x = x.reshape(B*self.np, T, -1)
        for lyr in self.layers: x = lyr(x)
        x = x.reshape(B, self.np, T, -1)
        m = torch.tanh(self.dec(x)) # (B, np, T, patch*2)
        m = m.reshape(B, self.np, T, self.patch, 2)\
             .permute(0,1,3,2,4).reshape(B, self.total, T, 2)[:, :self.freq_bins]
        sr, si = spec[:,:self.freq_bins,...,0], spec[:,:self.freq_bins,...,1]
        mr, mi = m[...,0], m[...,1]
        return torch.stack([sr*mr - si*mi, si*mr + sr*mi], -1)


# ══════════════════════════════════════════════════════════════════════════════
# Model 3 – Deep SSM  (S4-style structured state space)
# ══════════════════════════════════════════════════════════════════════════════
class S4Block(nn.Module):
    """Diagonal S4 block with real-valued parallel scan approximation."""
    def __init__(self, d, d_state=64):
        super().__init__()
        self.norm  = nn.LayerNorm(d)
        self.A_log = nn.Parameter(-torch.rand(d, d_state))   # stable negative real
        self.B     = nn.Parameter(torch.randn(d, d_state)*0.1)
        self.C     = nn.Parameter(torch.randn(d, d_state)*0.1)
        self.D     = nn.Parameter(torch.ones(d))
        self.log_dt= nn.Parameter(torch.linspace(-3,0,d).unsqueeze(-1).expand(-1,d_state).clone())
        self.gate  = nn.Sequential(nn.Linear(d, d*2), nn.GLU())
        self.norm2 = nn.LayerNorm(d)
        self.ffn   = nn.Sequential(nn.Linear(d, d*2), nn.GELU(), nn.Linear(d*2, d))

    def forward(self, x):           # (B,L,d)
        res = x; x = self.norm(x)
        B, L, D = x.shape
        dt = torch.exp(self.log_dt)             # (D,N) positive
        A  = -torch.exp(self.A_log)             # (D,N) negative → stable
        # ZOH discretisation
        dA = torch.exp(dt * A)                  # (D,N)
        dB = dt * self.B                        # (D,N)
        # Parallel scan: h_t = dA*h_{t-1} + dB*x_t → approx via cumsum
        # x: (B,L,D)
        u  = x.unsqueeze(-1) * dB.unsqueeze(0).unsqueeze(0)  # (B,L,D,N)
        # log-domain cumsum for numerical stability
        dA_exp = dA.unsqueeze(0).unsqueeze(0).expand(B,L,-1,-1)
        # h_t ≈ cumsum of (u_s * prod_{j=s+1}^t dA)
        # Use cumulative product via log-cumsum
        log_dA = torch.log(dA_exp.abs() + 1e-8)
        cum_logA = torch.cumsum(log_dA, dim=1)              # (B,L,D,N)
        h = u * torch.exp(cum_logA - log_dA)               # approx scan
        y = (h * self.C.unsqueeze(0).unsqueeze(0)).sum(-1)  # (B,L,D)
        y = y + x * self.D
        y = self.gate(torch.cat([y, res], -1)) if False else y + res
        y = y + self.ffn(self.norm2(y))
        return y

class DeepSSM(nn.Module):
    """Deep SSM (S4-based) speech enhancer.  In/out: (B,F,T,2)"""
    def __init__(self, freq_bins=FREQ_BIN, d=64, n_layers=6, d_state=32):
        super().__init__()
        self.enc    = nn.Linear(freq_bins*2, d)
        self.layers = nn.ModuleList([S4Block(d, d_state) for _ in range(n_layers)])
        self.dec    = nn.Linear(d, freq_bins*2)
        self.freq_bins = freq_bins

    def forward(self, spec):        # (B,F,T,2)
        B, F, T, _ = spec.shape
        # collapse freq into feature dim, run over time
        x = spec.permute(0,2,1,3).reshape(B, T, F*2)   # 
        x = spec.permute(0,2,1,3).reshape(B, T, F*2)
        x = self.enc(x)
        for lyr in self.layers: x = lyr(x)
        m = torch.tanh(self.dec(x)).reshape(B, T, F, 2).permute(0,2,1,3)
        sr, si = spec[...,0], spec[...,1]
        mr, mi = m[...,0], m[...,1]
        return torch.stack([sr*mr - si*mi, si*mr + sr*mi], -1)


class _DSC(nn.Module):
    def __init__(self, ch, k, d):
        super().__init__()
        p = (k-1)*d//2
        self.dw = nn.Conv1d(ch,ch,k,dilation=d,padding=p,groups=ch)
        self.pw = nn.Conv1d(ch,ch,1)
        self.b1 = nn.GroupNorm(1,ch); self.b2 = nn.GroupNorm(1,ch); self.a = nn.PReLU()
    def forward(self, x): return x + self.pw(self.a(self.b2(self.dw(self.a(self.b1(x))))))

class ConvTasNet(nn.Module):
    def __init__(self, fb= 257, ch=256, k=3, nb=8, nr=3):
        super().__init__()
        feat = fb*2
        self.enc = nn.Sequential(nn.Linear(feat,ch), nn.ReLU())
        lyr = []
        for _ in range(nr):
            for b in range(nb): lyr.append(_DSC(ch,k,2**b))
        self.tcn = nn.Sequential(*lyr); self.dec = nn.Linear(ch,feat)
    def forward(self, spec):
        B,F,T,_ = spec.shape
        x = spec.permute(0,2,1,3).reshape(B,T,F*2)
        x = self.enc(x).transpose(1,2); x = self.tcn(x).transpose(1,2)
        m = torch.tanh(self.dec(x)).reshape(B,T,F,2).permute(0,2,1,3)
        sr,si = spec[...,0],spec[...,1]; mr,mi = m[...,0],m[...,1]
        return torch.stack([sr*mr-si*mi, si*mr+sr*mi], -1)
