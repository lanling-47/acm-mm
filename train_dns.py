import torch
import torch.nn as nn
import torch.optim as optim
import soundfile as sf
import os
import glob
import random
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler

from torchmetrics.audio.pesq import PerceptualEvaluationSpeechQuality
# 确保你的 loss.py 在同目录下
from loss import HybridLoss 

# 导入完美 32 维对齐的终极架构
from tcn_gtcrn import StreamGTCRN_TCN as GTCRN, get_tcn_initial_cache

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 1. 动态混音 Dataset (防死循环工业级版本)
# ==========================================
class DNSDynamicMixDataset(Dataset):
    def __init__(self, clean_dir, noise_dir, target_length_s=5.0, sr=16000, snr_range=(5, 25)):
        self.sr = sr
        self.target_length = int(target_length_s * sr)
        self.snr_range = snr_range
        
        print("🔍 正在扫描 DNS3 音频文件...")
        self.clean_files = glob.glob(os.path.join(clean_dir, '**', '*.wav'), recursive=True)
        self.noise_files = glob.glob(os.path.join(noise_dir, '**', '*.wav'), recursive=True)
        print(f"✅ 找到 {len(self.clean_files)} 条纯净语音，{len(self.noise_files)} 条环境噪声")

    def __len__(self):
        return len(self.clean_files)
        
    def _read_random_crop(self, file_path):
        try:
            info = sf.info(file_path)
            total_frames = info.frames
            
            if total_frames <= 0:
                return np.zeros(self.target_length, dtype=np.float32)
            
            if total_frames <= self.target_length:
                audio, _ = sf.read(file_path, dtype='float32')
                if len(audio) == 0:
                    return np.zeros(self.target_length, dtype=np.float32)
                    
                repeats = (self.target_length // len(audio)) + 1
                audio = np.tile(audio, repeats)[:self.target_length]
            else:
                start_frame = random.randint(0, total_frames - self.target_length)
                audio, _ = sf.read(file_path, frames=self.target_length, start=start_frame, dtype='float32')
                
            if len(audio.shape) > 1:
                audio = audio[:, 0]
            return audio
            
        except Exception as e:
            return np.zeros(self.target_length, dtype=np.float32)

    def __getitem__(self, idx):
        clean_audio = self._read_random_crop(self.clean_files[idx])
        noise_idx = random.randint(0, len(self.noise_files) - 1)
        noise_audio = self._read_random_crop(self.noise_files[noise_idx])
        
        clean_rms = np.sqrt(np.mean(clean_audio**2) + 1e-8)
        noise_rms = np.sqrt(np.mean(noise_audio**2) + 1e-8)
        
        snr = random.uniform(self.snr_range[0], self.snr_range[1])
        if noise_rms > 0:
            snr_scalar = 10 ** (snr / 20.0)
            noise_scale = clean_rms / (snr_scalar * noise_rms)
            scaled_noise = noise_audio * noise_scale
        else:
            scaled_noise = noise_audio
            
        noisy_audio = clean_audio + scaled_noise
        
        max_amp = np.max(np.abs(noisy_audio))
        if max_amp > 0.99:
            scale_down = 0.99 / max_amp
            noisy_audio *= scale_down
            clean_audio *= scale_down 
            
        return {
            'input_features': torch.from_numpy(noisy_audio),
            'labels': torch.from_numpy(clean_audio)
        }

def get_dataloader(clean_dir, noise_dir, batch_size=128):
    full_dataset = DNSDynamicMixDataset(clean_dir, noise_dir)
    total_len = len(full_dataset)
    
    val_size = 200 
    train_size = total_len - val_size
    
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    train_dl = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                          num_workers=8, pin_memory=True, drop_last=True)
    test_dl = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, 
                         num_workers=4, pin_memory=True)
                         
    return train_dl, test_dl

# ==========================================
# 2. 评估函数
# ==========================================
def evaluate(model, dataloader, device):
    model.eval()
    total_loss = 0.0
    count = 0
    
    loss_fn = HybridLoss().to(device)
    pesq_metric = PerceptualEvaluationSpeechQuality(fs=16000, mode='wb').to(device)
    window = torch.hann_window(512).pow(0.5).to(device)

    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Evaluating", leave=False)
        for batch in pbar:
            inputs = batch['input_features'].to(device)
            targets = batch['labels'].to(device) 

            inp_spec = torch.view_as_real(torch.stft(inputs, 512, 256, 512, window, return_complex=True))
            tgt_spec = torch.view_as_real(torch.stft(targets, 512, 256, 512, window, return_complex=True))

            with torch.amp.autocast('cuda', enabled=device.type == 'cuda'):
                pred_spec, _ = model(inp_spec) 
                loss = loss_fn(pred_spec, tgt_spec)
            total_loss += loss.item()

            pred_spec = pred_spec.float() 
            pred_spec_c = torch.complex(pred_spec[..., 0], pred_spec[..., 1])
            pred_wav = torch.istft(pred_spec_c, 512, 256, 512, window, length=targets.shape[-1])

            try:
                pesq_metric.update(pred_wav, targets)
            except:
                pass 
            count += 1

    avg_loss = total_loss / count if count > 0 else 0
    try:
        avg_pesq = pesq_metric.compute().item()
        pesq_metric.reset() 
    except:
        avg_pesq = 0.0

    return avg_loss, avg_pesq

# ==========================================
# 3. 核心训练循环 (去除 EMA 版)
import torch.optim as optim
# ==========================================
def train_loop(model, train_dl, test_dl, resume_training=True):
    os.makedirs('checkpoints', exist_ok=True)
    
    epochs = 200 
    start_epoch = 0
    warmup_epochs = 3
    # 🚀 给新模型匹配大火候的初始学习率！
    MAX_LR = 1e-3 # 0.001 
    optimizer = optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=1e-4) 
    # 2. 调度器：最稳妥的余弦退火（不搞花里胡哨的 Warmup，直接平滑下降） # 假设你的总训练轮数是 EPOCHS (比如 150) 
    scheduler = optim.lr_scheduler.CosineAnnealingLR( optimizer, T_max=epochs, eta_min=1e-5) # 跑到第 150 轮时，刚好降到 5e-5 完美收尾 )

    
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')

    # 权重加载逻辑
    loaded_ckpt = None
    if resume_training:
        ckpt_pesq_path = 'checkpoints/gtcrn_best_pesq_all.pth'
        ckpt_loss_path = 'checkpoints/gtcrn_best_loss.pth'

        if os.path.exists(ckpt_pesq_path):
            print(f"🔄 检测到高 PESQ 权重，正在加载: {ckpt_pesq_path}")
            loaded_ckpt = torch.load(ckpt_pesq_path, map_location=device)
        elif os.path.exists(ckpt_loss_path):
            print(f"🔄 检测到低 Loss 权重，正在加载: {ckpt_loss_path}")
            loaded_ckpt = torch.load(ckpt_loss_path, map_location=device)

        if loaded_ckpt:
            if 'model_state_dict' in loaded_ckpt:
                model.load_state_dict(loaded_ckpt['model_state_dict'])
                if 'epoch' in loaded_ckpt: start_epoch = loaded_ckpt['epoch'] + 1
                if 'optimizer_state_dict' in loaded_ckpt: optimizer.load_state_dict(loaded_ckpt['optimizer_state_dict'])
                if 'scaler_state_dict' in loaded_ckpt: scaler.load_state_dict(loaded_ckpt['scaler_state_dict'])
            else:
                model.load_state_dict(loaded_ckpt)
            print("✅ 权重加载成功！")

    print(f"📊 训练前基准评估...")
    # 🚀 核心修改：直接评估原模型
    best_loss, best_pesq = evaluate(model, test_dl, device)
    if not loaded_ckpt:
        best_loss, best_pesq = float('inf'), 0.0
    print(f"🌟 当前状态 - Val Loss: {best_loss:.4f}, PESQ: {best_pesq:.3f}")

    print(f"🚀 开始训练 (AMP开启, 无EMA) 设备: {device}")
    window = torch.hann_window(512).pow(0.5).to(device)
    loss_fn = HybridLoss().to(device)

    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loss = 0
        train_batches = 0
        pbar = tqdm(train_dl, desc=f"Epoch {epoch+1}/{epochs}")
        
        for batch in pbar:
            inputs = batch['input_features'].to(device)
            targets = batch['labels'].to(device)

            inp_spec = torch.view_as_real(torch.stft(inputs, 512, 256, 512, window, return_complex=True))
            tgt_spec = torch.view_as_real(torch.stft(targets, 512, 256, 512, window, return_complex=True))

            optimizer.zero_grad()
            
            with torch.amp.autocast('cuda', enabled=device.type == 'cuda'):
                pred_spec, _ = model(inp_spec)
                loss = loss_fn(pred_spec, tgt_spec)
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            
            epoch_loss += loss.item()
            train_batches += 1
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        # 🚀 核心修改：验证阶段直接使用原模型
        val_loss, val_pesq = evaluate(model, test_dl, device)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"✅ Epoch {epoch+1} | LR: {current_lr:.2e} | Train Loss: {epoch_loss/train_batches:.4f} | Val Loss: {val_loss:.4f} | Val PESQ: {val_pesq:.3f}")
        
        scheduler.step()
        
        # 🚀 核心修改：保存原模型参数
        save_state = {
            'epoch': epoch, 
            'model_state_dict': model.state_dict(), 
            'optimizer_state_dict': optimizer.state_dict(), 
            'scaler_state_dict': scaler.state_dict(),
            'loss': val_loss, 'pesq': val_pesq
        }
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(save_state, 'checkpoints/gtcrn_best_loss.pth')
            print("💾 最佳 Loss 模型已保存")
        if val_pesq > best_pesq:
            best_pesq = val_pesq
            torch.save(save_state, 'checkpoints/gtcrn_best_pesq.pth')
            print("💾 最佳 PESQ 模型已保存")

        # 每 3 轮自动导出音频，主观听感验证
        if (epoch + 1) % 3 == 0:
            os.makedirs('test_wavs', exist_ok=True)
            test_file = "test_wavs/mix1.wav"
            
            if os.path.exists(test_file):
                out_file = f"test_wavs/enh_epoch_{epoch+1}.wav"
                model.eval() # 🚀 使用原模型导出
                inference_offline(model, test_file, out_file, device)
                print(f"🎧 主观听感盲测就绪！第 {epoch+1} 轮音频已导出至: {out_file}")
            else:
                print(f"⚠️ 警告：找不到 {test_file}。请放置该文件以启用自动导出！")

# ==========================================
# 4. 推理验证
# ==========================================
# ==========================================
# 4. 推理验证 (修复版)
# ==========================================
def inference_offline(model, noisy_path, output_path, device):
    wav, sr = sf.read(noisy_path, dtype='float32')
    x = torch.from_numpy(wav).unsqueeze(0).to(device) 
    window = torch.hann_window(512).pow(0.5).to(device)
    
    x_spec = torch.view_as_real(torch.stft(x, 512, 256, 512, window, return_complex=True))
    
    with torch.no_grad(): 
        y_spec, _ = model(x_spec)
        
    y_spec_c = torch.complex(y_spec[..., 0], y_spec[..., 1])
    y_wav = torch.istft(y_spec_c, 512, 256, 512, window, length=len(wav)).cpu().squeeze().numpy()
    
    # 🚀 修复 1：使用 99.9% 分位数归一化，直接无视极端毛刺！
    p99 = np.percentile(np.abs(y_wav), 99.9)
    if p99 > 1e-5:
        # 将绝大部分声音的主体拉到 0.9 的舒适音量
        y_wav = (y_wav / p99) * 0.9 
    
    # 最终兜底，切掉那些超过 1.0 的毛刺防爆音
    y_wav = np.clip(y_wav, -1.0, 1.0)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    sf.write(output_path, y_wav, 16000)


def inference_streaming(model, noisy_path, output_path, device):
    wav, sr = sf.read(noisy_path, dtype='float32')
    x = torch.from_numpy(wav).unsqueeze(0).to(device)
    window = torch.hann_window(512).pow(0.5).to(device)
    
    x_spec = torch.view_as_real(torch.stft(x, 512, 256, 512, window, return_complex=True)) 
    
    # 🚀 修复 2：极度致命的维度 Bug！你的新模型 C=32，这里必须传 32 否则流式必崩
    caches = [c.to(device) for c in get_tcn_initial_cache(batch_size=1, channels=32)]
    outputs = []
    
    with torch.no_grad():
        for t in tqdm(range(x_spec.shape[2]), desc="Streaming"):
            frame_in = x_spec[:, :, t:t+1, :]
            frame_out, caches = model(frame_in, caches)
            outputs.append(frame_out)
            
    full_spec = torch.cat(outputs, dim=2) 
    full_spec_c = torch.complex(full_spec[..., 0], full_spec[..., 1])
    y_wav = torch.istft(full_spec_c, 512, 256, 512, window, length=len(wav)).cpu().squeeze().numpy()
    
    # 🚀 同样使用鲁棒的 99.9% 分位数归一化
    p99 = np.percentile(np.abs(y_wav), 99.9)
    if p99 > 1e-5:
        y_wav = (y_wav / p99) * 0.9
        
    y_wav = np.clip(y_wav, -1.0, 1.0)
    
    sf.write(output_path, y_wav, 16000)

if __name__ == "__main__":
    clean_path = "/root/autodl-tmp/DNS-Challenge/datasets/datasets/clean/mandarin_speech"
    noise_path = "/root/autodl-tmp/DNS-Challenge/datasets/datasets/noise"
    
    train_dl, test_dl = get_dataloader(clean_path, noise_path, batch_size=128)
    model = GTCRN().to(device)
    
    RESUME_TRAINING = True  
    train_loop(model, train_dl, test_dl, resume_training=RESUME_TRAINING)
    
    noisy_file = "test_wavs/mix1.wav"   
    if os.path.exists(noisy_file) and os.path.exists('checkpoints/gtcrn_best_pesq.pth'):
        print("\n🚀 开始最终推理验证...")
        model.load_state_dict(torch.load('checkpoints/gtcrn_best_pesq.pth', map_location=device)['model_state_dict'])
        model.eval()
        inference_offline(model, noisy_file, "test_wavs/enh_offline.wav", device)
        inference_streaming(model, noisy_file, "test_wavs/enh_stream.wav", device)