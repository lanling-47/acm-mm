import torch
import torch.nn as nn
import numpy as np
from einops import rearrange

# --- 基础模块：保持不变或微调 ---

class ERB(nn.Module):
    def __init__(self, erb_subband_1, erb_subband_2, nfft=512, high_lim=8000, fs=16000):
        super().__init__()
        erb_filters = self.erb_filter_banks(erb_subband_1, erb_subband_2, nfft, high_lim, fs)
        nfreqs = nfft // 2
        self.erb_subband_1 = erb_subband_1
        self.erb_fc = nn.Linear(nfreqs - erb_subband_1, erb_subband_2, bias=False)
        self.ierb_fc = nn.Linear(erb_subband_2, nfreqs - erb_subband_1, bias=False)
        self.erb_fc.weight = nn.Parameter(erb_filters, requires_grad=False)
        self.ierb_fc.weight = nn.Parameter(erb_filters.T, requires_grad=False)

    def hz2erb(self, freq_hz):
        return 21.4 * np.log10(0.00437 * freq_hz + 1)

    def erb2hz(self, erb_f):
        return (10**(erb_f / 21.4) - 1) / 0.00437

    def erb_filter_banks(self, erb_subband_1, erb_subband_2, nfft=512, high_lim=8000, fs=16000):
        low_lim = erb_subband_1 / nfft * fs
        erb_low = self.hz2erb(low_lim)
        erb_high = self.hz2erb(high_lim)
        erb_points = np.linspace(erb_low, erb_high, erb_subband_2)
        bins = np.round(self.erb2hz(erb_points) / fs * nfft).astype(np.int32)
        erb_filters = np.zeros([erb_subband_2, nfft // 2], dtype=np.float32)
        erb_filters[0, bins[0]:bins[1]] = (bins[1] - np.arange(bins[0], bins[1]) + 1e-12) / (bins[1] - bins[0] + 1e-12)
        for i in range(erb_subband_2 - 2):
            erb_filters[i + 1, bins[i]:bins[i+1]] = (np.arange(bins[i], bins[i+1]) - bins[i] + 1e-12) / (bins[i+1] - bins[i] + 1e-12)
            erb_filters[i + 1, bins[i+1]:bins[i+2]] = (bins[i+2] - np.arange(bins[i+1], bins[i + 2]) + 1e-12) / (bins[i + 2] - bins[i+1] + 1e-12)
        erb_filters[-1, bins[-2]:bins[-1]+1] = 1 - erb_filters[-2, bins[-2]:bins[-1]+1]
        return torch.from_numpy(np.abs(erb_filters[:, erb_subband_1:]))

    def bm(self, x):
        x_low = x[..., :self.erb_subband_1]
        x_high = self.erb_fc(x[..., self.erb_subband_1:])
        return torch.cat([x_low, x_high], dim=-1)

    def bs(self, x_erb):
        x_erb_low = x_erb[..., :self.erb_subband_1]
        x_erb_high = self.ierb_fc(x_erb[..., self.erb_subband_1:])
        return torch.cat([x_erb_low, x_erb_high], dim=-1)

class SFE(nn.Module):
    def __init__(self, kernel_size=3, stride=1):
        super().__init__()
        self.kernel_size = kernel_size
        self.unfold = nn.Unfold(kernel_size=(1, kernel_size), stride=(1, stride), padding=(0, (kernel_size-1)//2))
        
    def forward(self, x):
        xs = self.unfold(x).reshape(x.shape[0], x.shape[1]*self.kernel_size, x.shape[2], x.shape[3])
        return xs

# --- 关键重构：用 TCN 替代 RNN ---

class StreamTCNBlock(nn.Module):
    """
    时域卷积块：替代原有 TRA 和 DPGRNN 的时域部分
    使用深度可分离卷积（Depthwise Conv）以适配 HTP 的加速特性
    """
    def __init__(self, channels, kernel_size=3, dilation=1):
        super().__init__()
        self.dilated_conv = nn.Conv2d(
            channels, channels, 
            kernel_size=(kernel_size, 1), 
            stride=1, 
            padding=0, # 流式推理在外面手动处理 Padding (Cache)
            dilation=(dilation, 1),
            groups=channels
        )
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.PReLU()

    def forward(self, x, cache):
        # x: (B, C, 1, F)
        # cache: (B, C, (kernel_size-1)*dilation, F)
        x_cat = torch.cat([cache, x], dim=2)
        new_cache = x_cat[:, :, 1:, :] # 更新缓存
        out = self.act(self.bn(self.dilated_conv(x_cat)))
        return out, new_cache

class TCN_TRA(nn.Module):
    """
    用卷积注意力替代递归注意力 (TRA)
    """
    def __init__(self, channels):
        super().__init__()
        self.conv_att = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 简单空间池化或全局特征提取
        zt = torch.mean(x.pow(2), dim=-1, keepdim=True) 
        at = self.conv_att(zt)
        return x * at

# --- 模块重组 ---

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups=1, use_deconv=False, is_last=False):
        super().__init__()
        conv_module = nn.ConvTranspose2d if use_deconv else nn.Conv2d
        kwargs = {'output_padding': (0, 1)} if use_deconv and stride[1] == 2 else {}
        self.conv = conv_module(in_channels, out_channels, kernel_size, stride, padding, groups=groups, **kwargs)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.Tanh() if is_last else nn.PReLU()
        
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class GTConvBlock_TCN(nn.Module):
    def __init__(self, in_channels, hidden_channels, kernel_size, stride, padding, dilation, use_deconv=False):
        super().__init__()
        conv_module = nn.ConvTranspose2d if use_deconv else nn.Conv2d
        self.sfe = SFE(kernel_size=3, stride=1)
        self.point_conv1 = conv_module(in_channels//2*3, hidden_channels, 1)
        self.point_bn1 = nn.BatchNorm2d(hidden_channels)
        self.point_act = nn.PReLU()

        # 核心改动：深度卷积
        self.depth_conv = conv_module(hidden_channels, hidden_channels, kernel_size,
                                     stride=stride, padding=padding,
                                     dilation=dilation, groups=hidden_channels)
        self.depth_bn = nn.BatchNorm2d(hidden_channels)
        self.depth_act = nn.PReLU()

        self.point_conv2 = conv_module(hidden_channels, in_channels//2, 1)
        self.point_bn2 = nn.BatchNorm2d(in_channels//2)
        
        self.tra = TCN_TRA(in_channels//2)

    def shuffle(self, x1, x2):
        x = torch.stack([x1, x2], dim=1)
        x = x.transpose(1, 2).contiguous()
        return x.view(x.shape[0], -1, x.shape[3], x.shape[4])

    def forward(self, x):
        x1, x2 = torch.chunk(x, chunks=2, dim=1)
        x1 = self.sfe(x1)
        h1 = self.point_act(self.point_bn1(self.point_conv1(x1)))
        h1 = self.depth_act(self.depth_bn(self.depth_conv(h1)))
        h1 = self.point_bn2(self.point_conv2(h1))
        h1 = self.tra(h1)
        return self.shuffle(h1, x2)

class TCN_Path(nn.Module):
    """
    替代原有 DPGRNN
    使用多层膨胀卷积覆盖时域特征
    """
    def __init__(self, channels, width):
        super().__init__()
        # Intra-Frequency: 处理频率维度的卷积 (替代 Intra-RNN)
        self.freq_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(1, 3), padding=(0, 1), groups=channels),
            nn.InstanceNorm2d(channels),
            nn.PReLU()
        )
        # Inter-Time: 时域膨胀卷积 (替代 Inter-RNN)
        self.time_tcn = StreamTCNBlock(channels, kernel_size=3, dilation=1)

    def forward(self, x, time_cache):
        # Frequency path
        x = x + self.freq_conv(x)
        # Time path (Streaming)
        out, next_cache = self.time_tcn(x, time_cache)
        x = x + out
        return x, next_cache

# --- 最终整合模型 ---

class GTCRN_HTP_Optimized(nn.Module):
    def __init__(self):
        super().__init__()
        self.erb = ERB(64, 64)
        self.sfe = SFE(3, 1)

        # Encoder
        self.en_convs = nn.ModuleList([
            ConvBlock(9, 16, (1,5), stride=(1,2), padding=(0,2)),
            ConvBlock(16, 16, (1,5), stride=(1,2), padding=(0,2), groups=2),
            GTConvBlock_TCN(16, 16, (3,3), stride=(1,1), padding=(1,1), dilation=(1,1)),
            GTConvBlock_TCN(16, 16, (3,3), stride=(1,1), padding=(2,1), dilation=(2,1)),
            GTConvBlock_TCN(16, 16, (3,3), stride=(1,1), padding=(5,1), dilation=(5,1))
        ])

        # 核心 TCN 路径
        self.tcn1 = TCN_Path(16, 32)
        self.tcn2 = TCN_Path(16, 32)

        # Decoder
        self.de_convs = nn.ModuleList([
            GTConvBlock_TCN(16, 16, (3,3), stride=(1,1), padding=(5,1), dilation=(5,1), use_deconv=True),
            GTConvBlock_TCN(16, 16, (3,3), stride=(1,1), padding=(2,1), dilation=(2,1), use_deconv=True),
            GTConvBlock_TCN(16, 16, (3,3), stride=(1,1), padding=(1,1), dilation=(1,1), use_deconv=True),
            ConvBlock(16, 16, (1,5), stride=(1,2), padding=(0,2), groups=2, use_deconv=True),
            ConvBlock(16, 2, (1,5), stride=(1,2), padding=(0,2), use_deconv=True, is_last=True)
        ])
        self.mask = Mask()

    def forward(self, spec, tcn1_cache, tcn2_cache):
        # spec: (B, F, T, 2)
        spec_ref = spec
        spec_real, spec_imag = spec[..., 0].permute(0,2,1), spec[..., 1].permute(0,2,1)
        spec_mag = torch.sqrt(spec_real**2 + spec_imag**2 + 1e-12)
        feat = torch.stack([spec_mag, spec_real, spec_imag], dim=1) # (B,3,T,256)

        feat = self.erb.bm(feat) # (B,3,T,128)
        feat = self.sfe(feat)    # (B,9,T,128)

        # Encoder with skip connections
        en_outs = []
        for conv in self.en_convs:
            feat = conv(feat)
            en_outs.append(feat)

        # TCN Paths
        feat, tcn1_cache = self.tcn1(feat, tcn1_cache)
        feat, tcn2_cache = self.tcn2(feat, tcn2_cache)

        # Decoder
        for i, de_conv in enumerate(self.de_convs):
            feat = de_conv(feat + en_outs[4-i])

        m = self.erb.bs(feat)
        spec_enh = self.mask(m, spec_ref.permute(0,3,2,1)).permute(0,3,2,1)
        return spec_enh, tcn1_cache, tcn2_cache

class Mask(nn.Module):
    def forward(self, mask, spec):
        s_real = spec[:,0] * mask[:,0] - spec[:,1] * mask[:,1]
        s_imag = spec[:,1] * mask[:,0] + spec[:,0] * mask[:,1]
        return torch.stack([s_real, s_imag], dim=1)

# --- 测试与复杂度检查 ---
if __name__ == "__main__":
    model = GTCRN_HTP_Optimized().eval()
    
    # 模拟输入 (B, F, T, 2)
    spec_in = torch.randn(1, 257, 1, 2)
    # TCN 缓存 (B, C, (k-1)*d, F) -> (1, 16, 2, 32)
    c1 = torch.zeros(1, 16, 2, 32)
    c2 = torch.zeros(1, 16, 2, 32)
    
    with torch.no_grad():
        out, nc1, nc2 = model(spec_in[:, 1:, :, :], c1, c2)
    
    print(f"Output shape: {out.shape}")
    # 检查参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total Parameters: {total_params / 1000:.2f} K")