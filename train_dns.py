import torch
import torch.nn as nn
import torch.optim as optim
import soundfile as sf
import os
import glob
import random
import numpy as np
import shutil
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler
from torchmetrics.audio.pesq import PerceptualEvaluationSpeechQuality

# ==========================================
# 导入你的模型和损失函数
# ==========================================
from loss import HybridLoss 
from tcn_gtcrn import StreamGTCRN_TCN as GTCRN, get_tcn_initial_cache

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 1. 数据预生成工具 (带数量检查，防止重复生成)
# ==========================================
def generate_fixed_dataset(clean_source_dir, noise_source_dir, output_root, 
                          total_samples=20000, val_count=1000, 
                          target_len_s=6.0, sr=16000):
    """
    预先生成固定数据集。
    逻辑：检查目标文件夹是否存在且文件数量是否足够。如果足够，直接跳过。
    """
    train_noisy_dir = os.path.join(output_root, 'train', 'noisy')
    val_noisy_dir = os.path.join(output_root, 'val', 'noisy')

    # === 核心检查逻辑 ===
    if os.path.exists(train_noisy_dir) and os.path.exists(val_noisy_dir):
        # 计算现有文件数量
        num_train = len(os.listdir(train_noisy_dir))
        num_val = len(os.listdir(val_noisy_dir))
        current_total = num_train + num_val
        
        if current_total >= total_samples:
            print(f"✅ 检测到数据集已完整存在于: {output_root}")
            print(f"   (Train: {num_train}, Val: {num_val}, Total: {current_total})")
            print("👉 跳过生成步骤，直接开始训练...")
            return
        else:
            print(f"⚠️ 数据集存在但不完整 ({current_total}/{total_samples})，准备补充生成...")
    else:
        print(f"🚀 未检测到数据集，准备在 {output_root} 生成...")

    # 准备目录结构
    dirs = {
        'train_clean': os.path.join(output_root, 'train', 'clean'),
        'train_noisy': os.path.join(output_root, 'train', 'noisy'),
        'val_clean': os.path.join(output_root, 'val', 'clean'),
        'val_noisy': os.path.join(output_root, 'val', 'noisy')
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    # 获取源文件
    print("🔍 正在扫描源音频文件...")
    clean_files = glob.glob(os.path.join(clean_source_dir, '**', '*.wav'), recursive=True)
    noise_files = glob.glob(os.path.join(noise_source_dir, '**', '*.wav'), recursive=True)
    target_samples = int(target_len_s * sr)

    if len(clean_files) == 0 or len(noise_files) == 0:
        raise ValueError("❌ 源文件夹为空！请检查 CLEAN_SRC 和 NOISE_SRC 路径。")

    print(f"   源文件池: Clean {len(clean_files)}, Noise {len(noise_files)}")

    # 开始生成
    for i in tqdm(range(total_samples), desc="Generating Data"):
        # 1. 确定是 Train 还是 Val
        if i < (total_samples - val_count):
            subset = 'train'
        else:
            subset = 'val'
            
        # 2. 检查该文件是否已存在 (断点续传)
        filename = f"file_{i:05d}.wav"
        save_path = os.path.join(dirs[f'{subset}_noisy'], filename)
        if os.path.exists(save_path):
            continue

        # 3. 随机读取和混合
        c_path = random.choice(clean_files)
        n_path = random.choice(noise_files)
        
        c_wav = read_random_crop(c_path, target_samples)
        if c_wav is None: continue 
        
        n_wav = read_random_crop(n_path, target_samples)
        if n_wav is None: n_wav = np.zeros_like(c_wav)

        # 混合 (SNR 0~15dB)
        snr = random.uniform(0, 15) 
        noisy_wav = mix_audio(c_wav, n_wav, snr)

        # 4. 保存文件
        sf.write(os.path.join(dirs[f'{subset}_clean'], filename), c_wav, sr)
        sf.write(os.path.join(dirs[f'{subset}_noisy'], filename), noisy_wav, sr)

    print(f"🎉 数据集准备完毕！")

def read_random_crop(file_path, target_len):
    try:
        info = sf.info(file_path)
        if info.frames <= 0: return None
        
        if info.frames <= target_len:
            audio, _ = sf.read(file_path, dtype='float32')
            if len(audio) == 0: return None
            repeats = (target_len // len(audio)) + 1
            audio = np.tile(audio, repeats)[:target_len]
        else:
            start = random.randint(0, info.frames - target_len)
            audio, _ = sf.read(file_path, frames=target_len, start=start, dtype='float32')
        
        if len(audio.shape) > 1: audio = audio[:, 0]
        return audio
    except:
        return None

def mix_audio(clean, noise, snr_db):
    clean_rms = np.sqrt(np.mean(clean**2) + 1e-8)
    noise_rms = np.sqrt(np.mean(noise**2) + 1e-8)
    if noise_rms == 0: return clean
    
    target_noise_rms = clean_rms / (10 ** (snr_db / 20))
    noise_scaled = noise * (target_noise_rms / noise_rms)
    noisy = clean + noise_scaled
    
    # 归一化防爆音
    max_amp = np.max(np.abs(noisy))
    if max_amp > 0.99:
        factor = 0.99 / max_amp
        noisy *= factor
        clean *= factor # Clean 也要跟着缩放
        
    return noisy

# ==========================================
# 2. 固定文件 Dataset
# ==========================================
class FixedFileDataset(Dataset):
    def __init__(self, root_dir, subset='train'):
        self.clean_dir = os.path.join(root_dir, subset, 'clean')
        self.noisy_dir = os.path.join(root_dir, subset, 'noisy')
        
        if not os.path.exists(self.noisy_dir):
            raise RuntimeError(f"❌ 数据集路径不存在: {self.noisy_dir}，请先运行生成步骤。")

        self.files = sorted(os.listdir(self.noisy_dir))
        print(f"📂 加载 {subset} 集: {len(self.files)} 条数据")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        filename = self.files[idx]
        noisy_path = os.path.join(self.noisy_dir, filename)
        clean_path = os.path.join(self.clean_dir, filename)
        
        try:
            noisy, _ = sf.read(noisy_path, dtype='float32')
            clean, _ = sf.read(clean_path, dtype='float32')
            return {
                'input_features': torch.from_numpy(noisy),
                'labels': torch.from_numpy(clean)
            }
        except:
            return {
                'input_features': torch.zeros(16000*6),
                'labels': torch.zeros(16000*6)
            }

def get_dataloader_fixed(data_root, batch_size=32):
    train_ds = FixedFileDataset(data_root, subset='train')
    val_ds = FixedFileDataset(data_root, subset='val')
    
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, 
                          num_workers=8, pin_memory=True, drop_last=True)
    test_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False, 
                          num_workers=4, pin_memory=True)
    return train_dl, test_dl

# ==========================================
# 3. 评估函数
# ==========================================
def evaluate(model, dataloader, device, calc_pesq=True):
    model.eval()
    total_loss = 0.0
    count = 0
    loss_fn = HybridLoss().to(device)
    window = torch.hann_window(512).pow(0.5).to(device)
    CUT_SAMPLES = int(16000 * 0.7)
    
    pesq_metric = None
    if calc_pesq:
        pesq_metric = PerceptualEvaluationSpeechQuality(fs=16000, mode='wb').to(device)

    desc = "Validating (PESQ)" if calc_pesq else "Validating (Loss)"
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc=desc, leave=False)
        for batch in pbar:
            inputs = batch['input_features'].to(device)
            targets = batch['labels'].to(device)

            inp_spec = torch.view_as_real(torch.stft(inputs, 512, 256, 512, window, return_complex=True))
            tgt_spec = torch.view_as_real(torch.stft(targets, 512, 256, 512, window, return_complex=True))

            with torch.amp.autocast('cuda', enabled=device.type == 'cuda'):
                pred_spec, _ = model(inp_spec) 
                loss = loss_fn(pred_spec, tgt_spec)
            total_loss += loss.item()

            if calc_pesq:
                pred_spec = pred_spec.float() 
                pred_spec_c = torch.complex(pred_spec[..., 0], pred_spec[..., 1])
                pred_wav = torch.istft(pred_spec_c, 512, 256, 512, window, length=targets.shape[-1])

                if pred_wav.shape[-1] > CUT_SAMPLES:
                    pred_wav = pred_wav[..., CUT_SAMPLES:]
                    targets = targets[..., CUT_SAMPLES:]

                try: pesq_metric.update(pred_wav, targets)
                except: pass
            
            count += 1

    avg_loss = total_loss / count if count > 0 else 0
    avg_pesq = 0.0
    if calc_pesq and pesq_metric:
        try: avg_pesq = pesq_metric.compute().item(); pesq_metric.reset()
        except: pass

    return avg_loss, avg_pesq

# ==========================================
# 4. 训练循环 (已修复 verbose 报错)
# ==========================================
def train_loop(model, train_dl, test_dl, resume_training=True):
    os.makedirs('checkpoints', exist_ok=True)
    
    epochs = 2000 
    start_epoch = 0
    MAX_LR = 1e-3 
    
    optimizer = optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=1e-4) 
    
    # 🚀 修复: 移除了 verbose 参数，防止报错
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-6
    )
    
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')

    best_loss = float('inf')
    best_pesq = 0.0
    loaded_ckpt = None

    if resume_training:
        ckpt_path = 'checkpoints/gtcrn_best_pesq.pth'
        # 如果 PESQ 模型不存在，尝试加载 Loss 模型
        if not os.path.exists(ckpt_path):
            ckpt_path = 'checkpoints/gtcrn_best_loss.pth'

        if os.path.exists(ckpt_path):
            print(f"🔄 加载权重: {ckpt_path}")
            loaded_ckpt = torch.load(ckpt_path, map_location=device)
            if 'model_state_dict' in loaded_ckpt:
                model.load_state_dict(loaded_ckpt['model_state_dict'])
                start_epoch = loaded_ckpt.get('epoch', 0) + 1
                #optimizer.load_state_dict(loaded_ckpt['optimizer_state_dict'])
                best_loss = loaded_ckpt.get('loss', float('inf'))
                best_pesq = loaded_ckpt.get('pesq', 0.0)
            else:
                model.load_state_dict(loaded_ckpt)
            print(f"✅ 恢复训练 - Epoch: {start_epoch}, Best PESQ: {best_pesq:.3f}")

    print("📊 基准评估...")
    val_loss, val_pesq = evaluate(model, test_dl, device, calc_pesq=True)
    scheduler.step(val_loss)
    print(f"🌟 起始状态 - Val Loss: {val_loss:.4f}, PESQ: {val_pesq:.3f}")

    best_loss = val_loss 
    best_pesq = val_pesq
    
    loss_fn = HybridLoss().to(device)
    window = torch.hann_window(512).pow(0.5).to(device)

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

        # 评估逻辑
        should_calc_pesq = ((epoch + 1) % 5 == 0) or (epoch == 0)
        val_loss, val_pesq = evaluate(model, test_dl, device, calc_pesq=should_calc_pesq)
        
        # 调度器更新
        scheduler.step(val_loss)
        
        current_lr = optimizer.param_groups[0]['lr']
        pesq_str = f"{val_pesq:.3f}" if should_calc_pesq else "Skipped"
        print(f"✅ Epoch {epoch+1} | LR: {current_lr:.2e} | Train Loss: {epoch_loss/train_batches:.4f} | Val Loss: {val_loss:.4f} | PESQ: {pesq_str}")
        
        # 保存逻辑
        save_state = {
            'epoch': epoch, 
            'model_state_dict': model.state_dict(), 
            'optimizer_state_dict': optimizer.state_dict(), 
            'scaler_state_dict': scaler.state_dict(),
            'loss': val_loss, 
            'pesq': val_pesq if should_calc_pesq else best_pesq 
        }

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(save_state, 'checkpoints/gtcrn_best_loss.pth')
            print("💾 最佳 Loss 模型已更新")

        if should_calc_pesq and val_pesq > best_pesq:
            best_pesq = val_pesq
            torch.save(save_state, 'checkpoints/gtcrn_best_pesq.pth')
            print(f"💾 最佳 PESQ 模型已更新: {best_pesq:.3f}")

if __name__ == "__main__":
    # 配置
    CLEAN_SRC = "/root/autodl-tmp/DNS-Challenge/datasets/datasets/clean/mandarin_speech"
    NOISE_SRC = "/root/autodl-tmp/DNS-Challenge/datasets/datasets/noise"
    
    # === 这里是你的固定数据集路径 ===
    # 第一次运行时会生成，第二次运行会检测到文件数量足够，直接跳过
    GENERATED_DATA_ROOT = "/root/autodl-tmp/fixed_dns_dataset_20k"

    # 1. 尝试生成 (内部有检查逻辑)
    generate_fixed_dataset(CLEAN_SRC, NOISE_SRC, GENERATED_DATA_ROOT, 
                          total_samples=20000, val_count=1000)
    
    # 2. 加载
    train_dl, test_dl = get_dataloader_fixed(GENERATED_DATA_ROOT, batch_size=128)
    
    model = GTCRN().to(device)
    
    # 3. 训练
    train_loop(model, train_dl, test_dl, resume_training=True)