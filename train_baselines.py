
import io, os, sys, warnings; warnings.filterwarnings('ignore')
import torch, torch.nn as nn, torch.optim as optim
import soundfile as sf, numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from datasets import load_dataset, Features, Value
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baseline import TaylorSENet, SPMamba, DeepSSM, ConvTasNet
from loss import HybridLoss
from torchmetrics.audio.pesq import PerceptualEvaluationSpeechQuality
from torchmetrics.audio.stoi import ShortTimeObjectiveIntelligibility

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SR,NF,HP,WL = 16000,512,256,512
EPOCHS,BS,LR = 30,4,3e-4
CK = 'checkpoints/baselines'; os.makedirs(CK, exist_ok=True)
os.environ['HF_HOME'] = '/root/autodl-tmp/huggingface_cache'
DATA = {
    'train': [f'/root/autodl-tmp/data/audio/VoiceBank-DEMAND-16k/data/train-0000{i}-of-00005.parquet' for i in range(5)],
    'test':  ['/root/autodl-tmp/data/audio/VoiceBank-DEMAND-16k/data/test-00000-of-00001.parquet']
}
print(f'Device: {DEV}')

def get_dl():
    feat = Features({'id': Value('string'),
        'clean': {'bytes': Value('binary'), 'path': Value('string')},
        'noisy': {'bytes': Value('binary'), 'path': Value('string')}})
    ds = load_dataset('parquet', data_files=DATA, features=feat, keep_in_memory=False)
    def dec(batch):
        c,n = [],[]
        for ci,ni in zip(batch['clean'], batch['noisy']):
            cw,_ = sf.read(io.BytesIO(ci['bytes']), dtype='float32')
            nw,_ = sf.read(io.BytesIO(ni['bytes']), dtype='float32')
            c.append(torch.tensor(cw)); n.append(torch.tensor(nw))
        batch['input_features'] = n; batch['labels'] = c; return batch
    ds = ds.map(dec, num_proc=4, batched=True, remove_columns=['id','clean','noisy'])
    ds.set_format(type='torch', columns=['input_features','labels'])
    def col(batch):
        n = torch.nn.utils.rnn.pad_sequence([b['input_features'] for b in batch], batch_first=True)
        c = torch.nn.utils.rnn.pad_sequence([b['labels'] for b in batch], batch_first=True)
        return {'input_features': n, 'labels': c}
    return (DataLoader(ds['train'], batch_size=BS, shuffle=True,  num_workers=4, collate_fn=col, pin_memory=True, drop_last=True),
            DataLoader(ds['test'],  batch_size=BS, shuffle=False, num_workers=4, collate_fn=col))

def sisnr(e, r):
    r=r-r.mean(); e=e-e.mean()
    a=(e@r)/(r@r+1e-8); proj=a*r; noise=e-proj
    return float(10*np.log10((proj@proj+1e-8)/(noise@noise+1e-8)))

def run_epoch(model, dl, opt, scaler, loss_fn, win, train=True):
    model.train() if train else model.eval()
    tot,cnt = 0.,0
    with (torch.enable_grad() if train else torch.no_grad()):
        for batch in tqdm(dl, desc='train' if train else 'val', leave=False):
            inp = batch['input_features'].to(DEV)
            tgt = batch['labels'].to(DEV)
            isp = torch.view_as_real(torch.stft(inp,NF,HP,WL,win,return_complex=True))
            tsp = torch.view_as_real(torch.stft(tgt,NF,HP,WL,win,return_complex=True))
            with torch.amp.autocast('cuda', enabled=DEV.type=='cuda'):
                out = model(isp); loss = loss_fn(out, tsp)
            if train:
                opt.zero_grad(); scaler.scale(loss).backward()
                scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(),5.)
                scaler.step(opt); scaler.update()
            tot += loss.item(); cnt += 1
    return tot/cnt

def evaluate(model, dl, win):
    model.eval()
    pesq_m = PerceptualEvaluationSpeechQuality(fs=SR, mode='wb').to(DEV)
    stoi_m = ShortTimeObjectiveIntelligibility(fs=SR).to(DEV)
    sisnr_l = []; SKIP = int(SR*0.7)
    with torch.no_grad():
        for batch in tqdm(dl, desc='eval', leave=False):
            inp = batch['input_features'].to(DEV)
            tgt = batch['labels'].to(DEV)
            isp = torch.view_as_real(torch.stft(inp,NF,HP,WL,win,return_complex=True))
            out = model(isp)
            pred = torch.istft(torch.view_as_complex(out.float()),NF,HP,WL,win,length=tgt.shape[-1])
            pe = pred[...,SKIP:] if pred.shape[-1]>SKIP else pred
            te = tgt[...,SKIP:]  if tgt.shape[-1]>SKIP  else tgt
            try: pesq_m.update(pe, te)
            except: pass
            try: stoi_m.update(pe, te)
            except: pass
            for i in range(pred.shape[0]):
                try: sisnr_l.append(sisnr(pred[i].cpu().numpy(), tgt[i].cpu().numpy()))
                except: pass
    p = pesq_m.compute().item(); pesq_m.reset()
    s = stoi_m.compute().item(); stoi_m.reset()
    return p, s, float(np.mean(sisnr_l)) if sisnr_l else float('nan')

def train_model(name, model, tr, te):
    print(f'\n{"="*55}\nTraining {name}  ({sum(p.numel() for p in model.parameters())/1e6:.2f}M params)\n{"="*55}')
    model = model.to(DEV)
    win = torch.hann_window(WL).pow(0.5).to(DEV)
    loss_fn = HybridLoss().to(DEV)
    opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda', enabled=DEV.type=='cuda')
    best = float('inf'); ck = f'{CK}/{name}_best.pth'
    for ep in range(1, EPOCHS+1):
        tl = run_epoch(model, tr, opt, scaler, loss_fn, win, True)
        vl = run_epoch(model, te, opt, scaler, loss_fn, win, False)
        sched.step()
        print(f'  Ep {ep:3d}/{EPOCHS} | lr={opt.param_groups[0]["lr"]:.1e} | train={tl:.4f} | val={vl:.4f}')
        if vl < best: best=vl; torch.save(model.state_dict(), ck); print(f'    saved ({best:.4f})')
    model.load_state_dict(torch.load(ck, map_location=DEV))
    return evaluate(model, te, win)

if __name__ == '__main__':
    print('Loading data...'); tr,te = get_dl(); print('Done.')
    models = [('TaylorSENet', TaylorSENet()), ('SP-Mamba', SPMamba()),
              ('Deep-SSM', DeepSSM()), ('Conv-TasNet', ConvTasNet())]
    results = {}
    for name, model in models:
        p,s,n = train_model(name, model, tr, te)
        results[name] = (p,s,n)
        print(f'\n  >> {name}: PESQ={p:.3f}  STOI={s:.3f}  SI-SNR={n:.2f}dB')
    print(f'\n{"="*55}')
    print(f'{"Model":<15}{"PESQ":>8}{"STOI":>8}{"SI-SNR":>10}')
    print('-'*55)
    for nm,(p,s,n) in results.items():
        print(f'{nm:<15}{p:>8.3f}{s:>8.3f}{n:>9.2f}dB')
    print('='*55)
