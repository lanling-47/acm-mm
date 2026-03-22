import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 1. 物理先验滤波器组 (保持不动)
# ==========================================
class ERB(nn.Module):
    def __init__(self, erb_subband_1=64, erb_subband_2=64, nfft=512, high_lim=8000, fs=16000):
        super().__init__()
        erb_filters = self.erb_filter_banks(erb_subband_1, erb_subband_2, nfft, high_lim, fs)
        nfreqs = nfft // 2 + 1
        self.erb_subband_1 = erb_subband_1
        
        self.erb_fc = nn.Linear(nfreqs - erb_subband_1, erb_subband_2, bias=False)
        self.ierb_fc = nn.Linear(erb_subband_2, nfreqs - erb_subband_1, bias=False)
        
        # 强行塞入物理滤波器，并冻结死
        self.erb_fc.weight = nn.Parameter(erb_filters, requires_grad=False)
        self.ierb_fc.weight = nn.Parameter(erb_filters.T, requires_grad=False)

    def hz2erb(self, freq_hz):
        return 21.4 * np.log10(0.00437 * freq_hz + 1)

    def erb2hz(self, erb_f):
        return (10 ** (erb_f / 21.4) - 1) / 0.00437

    def erb_filter_banks(self, erb_subband_1, erb_subband_2, nfft=512, high_lim=8000, fs=16000):
        low_lim = erb_subband_1 / nfft * fs
        erb_low = self.hz2erb(low_lim)
        erb_high = self.hz2erb(high_lim)
        erb_points = np.linspace(erb_low, erb_high, erb_subband_2)
        bins = np.round(self.erb2hz(erb_points) / fs * nfft).astype(np.int32)
        erb_filters = np.zeros([erb_subband_2, nfft // 2 + 1], dtype=np.float32)

        erb_filters[0, bins[0]:bins[1]] = (bins[1] - np.arange(bins[0], bins[1]) + 1e-12) / (bins[1] - bins[0] + 1e-12)
        for i in range(erb_subband_2 - 2):
            erb_filters[i + 1, bins[i]:bins[i+1]] = (np.arange(bins[i], bins[i+1]) - bins[i] + 1e-12) / (bins[i+1] - bins[i] + 1e-12)
            erb_filters[i + 1, bins[i+1]:bins[i+2]] = (bins[i+2] - np.arange(bins[i+1], bins[i + 2]) + 1e-12) / (bins[i + 2] - bins[i+1] + 1e-12)

        erb_filters[-1, bins[-2]:bins[-1]+1] = 1 - erb_filters[-2, bins[-2]:bins[-1]+1]
        erb_filters = erb_filters[:, erb_subband_1:]
        return torch.from_numpy(np.abs(erb_filters))
    
    def bm(self, x):
        """x: (B,C,T,F)"""
        x_low = x[..., :self.erb_subband_1]
        x_high = self.erb_fc(x[..., self.erb_subband_1:])
        return torch.cat([x_low, x_high], dim=-1)
    
    def bs(self, x_erb):
        """x: (B,C,T,F_erb)"""
        x_erb_low = x_erb[..., :self.erb_subband_1]
        x_erb_high = self.ierb_fc(x_erb[..., self.erb_subband_1:])
        return torch.cat([x_erb_low, x_erb_high], dim=-1)

# ==========================================
# 2. 基础卷积块 (全网统一 SiLU 激活)
# ==========================================
class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, k, s, p, deconv=False, last=False, op=(0, 0)):
        super().__init__()
        self.last = last 
        
        if last:
            kw = {'output_padding': op} if deconv else {}
            self.c = nn.ConvTranspose2d(in_c, out_c, k, s, p, bias=False, **kw)
        elif in_c <= 3 and not deconv:
            self.c = nn.Conv2d(in_c, out_c, k, s, p, bias=False)
        else:
            if deconv:
                self.c = nn.Sequential(
                    nn.ConvTranspose2d(in_c, in_c, k, s, p, output_padding=op, groups=in_c, bias=False),
                    nn.Conv2d(in_c, out_c, 1, 1, 0, bias=False)
                )
            else:
                self.c = nn.Sequential(
                    nn.Conv2d(in_c, in_c, k, s, p, groups=in_c, bias=False),
                    nn.Conv2d(in_c, out_c, 1, 1, 0, bias=False)
                )

        self.bn = nn.BatchNorm2d(out_c)
        # 🚀 优化：全网统一使用 SiLU，去除了 PReLU 的学习参数，平滑性更好
        self.act = nn.Identity() if last else nn.SiLU()
        
    def forward(self, x):
        if self.last:
            return self.act(self.c(x))
        else:
            return self.act(self.bn(self.c(x)))

# ==========================================
# 3. 时频联合 2D 因果卷积块 (保留 SiLU 门控)
# ==========================================
class CausalResTCN_2D(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.dilation = dilation
        hidden_c = channels * 2  
        
        self.in_conv = nn.Conv2d(channels, hidden_c, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_c)
        self.act1 = nn.SiLU() 
        
        self.depth_conv2d = nn.Conv2d(
            hidden_c, hidden_c, kernel_size=(3, 5), 
            dilation=(dilation, 1), groups=hidden_c, bias=False, padding=(0, 2)
        )
        self.bn2 = nn.BatchNorm2d(hidden_c)
        self.act2 = nn.SiLU() 
        
        self.out_conv = nn.Conv2d(hidden_c, channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)
        
        nn.init.constant_(self.bn3.weight, 0)

    def forward(self, x, cache=None):
        res = x
        x = self.act1(self.bn1(self.in_conv(x)))
        
        if cache is not None:
            x_pad = torch.cat([cache, x], dim=2)
            out = self.depth_conv2d(x_pad)
            next_cache = x_pad[:, :, 1:, :] 
        else:
            pad_l = 2 * self.dilation
            x_pad = F.pad(x, (0, 0, pad_l, 0)) 
            out = self.depth_conv2d(x_pad)
            next_cache = None
            
        x = self.bn2(out)
        x = self.act2(x) 
        
        x = self.bn3(self.out_conv(x))
        return x + res, next_cache

# ==========================================
# 4. 🚀 TCN 瓶颈层 (加入双重注意力机制破解齿音发闷)
# ==========================================
class TCN_Bottleneck_Fixed(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # 满血 8 层，保证极限 PESQ 和混响抑制能力
        dilations = [1, 2, 4, 8, 1, 2, 4, 8]
        self.layers = nn.ModuleList([
            CausalResTCN_2D(channels, d) for d in dilations
        ])
        
        # 🚀 提分与齿音清晰度核心：双重注意力机制 (Dual Attention)
        
        # 1. 通道注意力 (感知不同特征图的全局重要性)
        self.channel_att = nn.Sequential(
            nn.AvgPool2d((1, 32)), 
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid()
        )
        
        # 2. 频率注意力 (感知不同频率的局部重要性，专治高频齿音模糊)
        # 将通道维度压缩为 1，生成 (B, 1, T, F) 的频率专属权重
        self.freq_att = nn.Sequential(
            nn.Conv2d(channels, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, x, caches=None):
        new_caches = []
        
        # 同时施加通道和频率权重的动态分配
        x = x * self.channel_att(x) * self.freq_att(x)
        
        for i, layer in enumerate(self.layers):
            c = caches[i] if caches is not None else None
            x, nc = layer(x, c)
            if caches is not None: 
                new_caches.append(nc)
            
        return x, new_caches

# ==========================================
# 5. 最终组合的主模型
# ==========================================
class StreamGTCRN_TCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.erb = ERB(64, 64) 
        
        C = 32
        
        self.en = nn.ModuleList([
            ConvBlock(3, C, (1, 5), (1, 2), (0, 2)), 
            ConvBlock(C, C, (1, 5), (1, 2), (0, 2)),
            ConvBlock(C, C, (1, 3), (1, 1), (0, 1)) 
        ])
        
        self.bottleneck = TCN_Bottleneck_Fixed(C)
        
        self.de = nn.ModuleList([
            ConvBlock(C, C, (1, 3), (1, 1), (0, 1)),
            ConvBlock(C, C, (1, 5), (1, 2), (0, 2), deconv=True, op=(0, 1)),   
            ConvBlock(C, 2, (1, 5), (1, 2), (0, 2), deconv=True, last=True, op=(0, 1)) 
        ])

    def forward(self, spec, caches=None):
        s_r = spec[..., 0].permute(0, 2, 1) 
        s_i = spec[..., 1].permute(0, 2, 1)
        mag = torch.sqrt(s_r**2 + s_i**2 + 1e-12)
        
        x = torch.stack([mag, s_r, s_i], dim=1)
        x = self.erb.bm(x)

        skips = []
        for l in self.en:
            x = l(x)
            skips.append(x)

        x, next_caches = self.bottleneck(x, caches)

        for i, l in enumerate(self.de):
            x = l(x + skips[len(skips)-1-i])

        mask = self.erb.bs(x) 
        
        mask_real = torch.clamp(mask[:, 0], -2.0, 2.0)
        mask_imag = torch.clamp(mask[:, 1], -2.0, 2.0)
        
        s = spec.permute(0, 3, 2, 1) 
        
        enh_r = s[:, 0] * mask_real - s[:, 1] * mask_imag
        enh_i = s[:, 1] * mask_real + s[:, 0] * mask_imag
        
        # 🚀 轻微减弱强增强，保留极高频空气感和自然度
        alpha = 0.9 
        enh_r = alpha * enh_r + (1 - alpha) * s[:, 0]
        enh_i = alpha * enh_i + (1 - alpha) * s[:, 1]
        
        return torch.stack([enh_r, enh_i], dim=-1).permute(0, 2, 1, 3), next_caches

# ==========================================
# 6. 流式推理缓存初始化助手
# ==========================================
def get_tcn_initial_cache(batch_size=1, channels=32, freq_dim=32):
    hidden_c = channels * 2
    # 匹配满血 8 层 TCN
    dilations = [1, 2, 4, 8, 1, 2, 4, 8]
    return [
        torch.zeros(batch_size, hidden_c, 2 * d, freq_dim) 
        for d in dilations
    ]

if __name__ == "__main__":
    from thop import profile, clever_format

    model = StreamGTCRN_TCN()
    model.eval()

    dummy_input = torch.randn(1, 257, 100, 2)

    macs, params = profile(model, inputs=(dummy_input,), verbose=False)
    macs_str, params_str = clever_format([macs, params], "%.3f")

    print(f"Parameters : {params_str}")
    print(f"MACs       : {macs_str}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n总参数量     : {total_params:,}")
    print(f"可训练参数量 : {trainable_params:,}")