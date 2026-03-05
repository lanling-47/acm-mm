import torch
import torch.nn as nn

class HybridLoss(nn.Module):
    def __init__(self, n_fft=512):
        super().__init__()
        self.n_fft = n_fft
        self.register_buffer('window', torch.hann_window(n_fft).pow(0.5))

    def forward(self, pred_stft, true_stft):
        device = pred_stft.device
        
        # 补回 0Hz 维度 (256->257)
        if pred_stft.shape[1] == self.n_fft // 2:
            B, _, T, _ = pred_stft.shape
            zeros = torch.zeros(B, 1, T, 2, device=device, dtype=pred_stft.dtype)
            pred_stft = torch.cat([zeros, pred_stft], dim=1)
            true_stft = torch.cat([zeros, true_stft], dim=1)
        
        pred_real, pred_imag = pred_stft[..., 0], pred_stft[..., 1]
        true_real, true_imag = true_stft[..., 0], true_stft[..., 1]
        
        # ================= 1. 频域压缩损失 =================
        # 加入 1e-8 防止纯静音片段导致的梯度爆炸或 NaN
        pred_mag = torch.sqrt(pred_real**2 + pred_imag**2 + 1e-8)
        true_mag = torch.sqrt(true_real**2 + true_imag**2 + 1e-8)
        
        # c=0.3 的幅度压缩，能让模型不过度关注高能量的元音，兼顾辅音
        mag_loss = nn.MSELoss()(pred_mag**0.3, true_mag**0.3)
        
        # 相位感知的复数损失 (分母加入 1e-8 极度重要)
        real_loss = nn.MSELoss()(
            pred_real / (pred_mag**0.7 + 1e-8), 
            true_real / (true_mag**0.7 + 1e-8)
        )
        imag_loss = nn.MSELoss()(
            pred_imag / (pred_mag**0.7 + 1e-8), 
            true_imag / (true_mag**0.7 + 1e-8)
        )
        
        # 频域总损失：幅度与复数的权重分配通常为 1:1 或 0.5:0.5
        freq_loss = mag_loss + real_loss + imag_loss
        
        # ================= 2. 时域 L1 损失 (替代 SI-SDR) =================
        y_pred = torch.istft(torch.complex(pred_real, pred_imag), 
                            self.n_fft, 256, self.n_fft, window=self.window)
        y_true = torch.istft(torch.complex(true_real, true_imag), 
                            self.n_fft, 256, self.n_fft, window=self.window)
        
        # 使用 L1 Loss 能够更好地保持波形的精细结构，对 PESQ 提升明显
        time_loss = nn.L1Loss()(y_pred, y_true)
        
        # ================= 3. 最终组合 =================
        # 权重经验值：频域数值较大，时域数值较小。
        # 这里放大 time_loss 使其梯度贡献与 freq_loss 处于同一量级
        total_loss = freq_loss * 10.0 + time_loss * 100.0
        
        return total_loss

if __name__ == "__main__":
    loss_func = HybridLoss()
    pred_stft = torch.randn(1, 256, 63, 2)
    true_stft = torch.randn(1, 256, 63, 2)
    loss = loss_func(pred_stft, true_stft)
    print(f"Optimized Loss: {loss.item():.4f}")