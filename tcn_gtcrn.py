import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # 👈 就是漏了这一句！

class ERB(nn.Module):
    # 你的网络需要 64 和 64，总共 128
    def __init__(self, erb_subband_1=64, erb_subband_2=64, nfft=512, high_lim=8000, fs=16000):
        super().__init__()
        erb_filters = self.erb_filter_banks(erb_subband_1, erb_subband_2, nfft, high_lim, fs)
        nfreqs = nfft // 2 + 1
        self.erb_subband_1 = erb_subband_1
        
        # 借用 Linear 算子，但纯做矩阵乘法
        self.erb_fc = nn.Linear(nfreqs - erb_subband_1, erb_subband_2, bias=False)
        self.ierb_fc = nn.Linear(erb_subband_2, nfreqs - erb_subband_1, bias=False)
        
        # 🚀 核心：强行塞入物理滤波器，并冻结死，绝不参与训练！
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
# 2. 基础卷积块 (Encoder / Decoder 复用)
# ==========================================
class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c, k, s, p, deconv=False, last=False, op=(0, 0)):
        super().__init__()
        self.last = last # 🚀 新增一个标志位记录自己是不是最后一层
        m = nn.ConvTranspose2d if deconv else nn.Conv2d
        kw = {'output_padding': op} if deconv else {}
        self.c = m(in_c, out_c, k, s, p, **kw)
        
        # 依然保留定义，防止加载旧 checkpoint 时报错
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.Identity() if last else nn.PReLU()
        
    def forward(self, x):
        if self.last:
            # 🚀 绝杀 Bug！预测 Mask 的最后一层直接输出卷积结果，绝对不经过 BN！
            return self.act(self.c(x))
        else:
            return self.act(self.bn(self.c(x)))

# ==========================================
# 3. 核心：时频联合 2D 因果卷积块 (NPU 友好)
# ==========================================
class CausalResTCN_2D(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.dilation = dilation
        hidden_c = channels * 2  
        
        # 1. 升维
        self.in_conv = nn.Conv2d(channels, hidden_c, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_c)
        self.act1 = nn.PReLU()
        
        # 2. 时频联合 2D 卷积
        self.depth_conv2d = nn.Conv2d(
            hidden_c, hidden_c, kernel_size=(3, 5), 
            dilation=(dilation, 1), groups=hidden_c, bias=False, padding=(0, 2)
        )
        self.bn2 = nn.BatchNorm2d(hidden_c)
        
        # GLU 门控
        self.glu_conv = nn.Conv2d(hidden_c, hidden_c * 2, 1, bias=False)
        self.bn_glu = nn.BatchNorm2d(hidden_c * 2)
        
        # 3. 降维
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
        
        # --- GLU ---
        x = self.bn_glu(self.glu_conv(x))
        x = F.glu(x, dim=1) 

        x = self.bn3(self.out_conv(x))
        return x + res, next_cache

# ==========================================
# 4. 修复了时序泄露的 TCN 瓶颈层
# ==========================================
class TCN_Bottleneck_Fixed(nn.Module):
    def __init__(self, channels):
        super().__init__()
        dilations = [1, 2, 4, 8, 1, 2, 4, 8]
        self.layers = nn.ModuleList([
            CausalResTCN_2D(channels, d) for d in dilations
        ])
        
        # 🚀 修复点 3: 频率维度的全局平均池化从 33 改为 32
        self.freq_att = nn.Sequential(
            nn.AvgPool2d((1, 32)), # 输出保持 (B, C, T, 1)
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x, caches=None):
        new_caches = []
        x = x * self.freq_att(x)
        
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
        # 🚀 修复点 4: 调用新的 ERB 尺寸
        self.erb = ERB(64, 64) # 最终降维至 128
        
        C = 32
        
        # Encoder: 128 -> 64 -> 32
        self.en = nn.ModuleList([
            ConvBlock(3, C, (1, 5), (1, 2), (0, 2)), 
            ConvBlock(C, C, (1, 5), (1, 2), (0, 2)),
            ConvBlock(C, C, (1, 3), (1, 1), (0, 1)) 
        ])
        
        self.bottleneck = TCN_Bottleneck_Fixed(C)
        
        # Decoder: 32 -> 64 -> 128
        # 🚀 修复点 5: 为了让 32 反卷积时能完美生成 64，64 生成 128，必须加上 op=(0, 1)
        self.de = nn.ModuleList([
            ConvBlock(C, C, (1, 3), (1, 1), (0, 1)),
            ConvBlock(C, C, (1, 5), (1, 2), (0, 2), deconv=True, op=(0, 1)),   # 32 -> 64
            ConvBlock(C, 2, (1, 5), (1, 2), (0, 2), deconv=True, last=True, op=(0, 1)) # 64 -> 128
        ])

    def forward(self, spec, caches=None):
        s_r = spec[..., 0].permute(0, 2, 1) 
        s_i = spec[..., 1].permute(0, 2, 1)
        mag = torch.sqrt(s_r**2 + s_i**2 + 1e-12)
        
        x = torch.stack([mag, s_r, s_i], dim=1)
        x = self.erb.bm(x) # (B, 3, T, 128)

        skips = []
        for l in self.en:
            x = l(x)
            skips.append(x)

        x, next_caches = self.bottleneck(x, caches)

        for i, l in enumerate(self.de):
            x = l(x + skips[len(skips)-1-i])

                # 获取预测的复数 Mask
        mask = self.erb.bs(x) 
        
        # 🚀 提分技巧：限制 Mask 的动态范围，防止过大的相位扭曲
        mask_real = torch.clamp(mask[:, 0], -2.0, 2.0)
        mask_imag = torch.clamp(mask[:, 1], -2.0, 2.0)
        
        s = spec.permute(0, 3, 2, 1) # (B, 2, T, F)
        
        # 复数乘法应用 Mask
        enh_r = s[:, 0] * mask_real - s[:, 1] * mask_imag
        enh_i = s[:, 1] * mask_real + s[:, 0] * mask_imag
        
        # 🚀 提分补丁：将预测结果与原始谱进行轻微加权融合 (Skip-connection at output)
        # 这一步能显著提升 VCTK 这种噪声不大的数据集下的听感饱满度
        alpha = 0.9 # 增强信号占比
        enh_r = alpha * enh_r + (1 - alpha) * s[:, 0]
        enh_i = alpha * enh_i + (1 - alpha) * s[:, 1]
        
        return torch.stack([enh_r, enh_i], dim=-1).permute(0, 2, 1, 3), next_caches

# ==========================================
# 6. 流式推理缓存初始化助手
# ==========================================
# 🚀 默认 freq_dim 更新为 32
def get_tcn_initial_cache(batch_size=1, channels=32, freq_dim=32):
    hidden_c = channels * 2
    dilations = [1, 2, 4, 8, 1, 2, 4, 8]
    return [
        torch.zeros(batch_size, hidden_c, 2 * d, freq_dim) 
        for d in dilations
    ]

if __name__ == "__main__":
    from thop import profile, clever_format

    model = StreamGTCRN_TCN()
    model.eval()

    # ✅ 修正：输入格式为 (B, F, T, 2)，不是 (B, T, F, 2)
    dummy_input = torch.randn(1, 257, 100, 2)

    macs, params = profile(model, inputs=(dummy_input,), verbose=False)
    macs_str, params_str = clever_format([macs, params], "%.3f")

    print(f"Parameters : {params_str}")
    print(f"MACs       : {macs_str}")

    # 手动统计
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n总参数量     : {total_params:,}")
    print(f"可训练参数量 : {trainable_params:,}")