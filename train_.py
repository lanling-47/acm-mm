import torch
import torch.nn as nn
import torch.optim as optim
import soundfile as sf
import io
import os
import numpy as np
from torch.utils.data import DataLoader
from datasets import load_dataset, Features, Value
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler

from torchmetrics.audio.pesq import PerceptualEvaluationSpeechQuality
from torchmetrics.audio.stoi import ShortTimeObjectiveIntelligibility

from tcn_gtcrn import StreamGTCRN_TCN as GTCRN, get_tcn_initial_cache
from loss import HybridLoss 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cache_dir = "/root/autodl-tmp/huggingface_cache"
os.makedirs(cache_dir, exist_ok=True)
os.environ['HF_HOME'] = cache_dir

# ================= 数据加载 =================
def get_dataloader(data_files):
    features = Features({
        'id': Value('string'),
        'clean': {'bytes': Value('binary'), 'path': Value('string')},
        'noisy': {'bytes': Value('binary'), 'path': Value('string')}
    })
    
    dataset = load_dataset("parquet", data_files=data_files, features=features, keep_in_memory=False)

    def decode_audio(batch):
        c_list, n_list = [], []
        for c, n in zip(batch['clean'], batch['noisy']):
            cw, _ = sf.read(io.BytesIO(c['bytes']), dtype='float32')
            nw, _ = sf.read(io.BytesIO(n['bytes']), dtype='float32')
            c_list.append(torch.tensor(cw))
            n_list.append(torch.tensor(nw))
        batch['input_features'] = n_list
        batch['labels'] = c_list
        return batch

    processed = dataset.map(decode_audio, num_proc=4, batched=True, remove_columns=['id', 'clean', 'noisy'])
    processed.set_format(type='torch', columns=['input_features', 'labels'])

    def collate_fn(batch):
        n = torch.nn.utils.rnn.pad_sequence([b['input_features'] for b in batch], batch_first=True)
        c = torch.nn.utils.rnn.pad_sequence([b['labels'] for b in batch], batch_first=True)
        return {'input_features': n, 'labels': c}

    train_dl = DataLoader(processed["train"], batch_size=16, shuffle=True, num_workers=4, collate_fn=collate_fn, pin_memory=True, drop_last=True)
    test_dl = DataLoader(processed["test"], batch_size=16, shuffle=False, num_workers=4, collate_fn=collate_fn)
    return train_dl, test_dl

# ================= 评估 =================
def evaluate(model, dataloader, device):
    model.eval()
    total_loss = 0.0
    count = 0
    
    # 定义跳过的参数
    SR = 16000
    SKIP_SECONDS = 0.5
    SKIP_SAMPLES = int(SR * SKIP_SECONDS)
    HOP_LENGTH = 256
    SKIP_FRAMES = SKIP_SAMPLES // HOP_LENGTH

    loss_fn = HybridLoss().to(device)
    pesq_metric = PerceptualEvaluationSpeechQuality(fs=SR, mode='wb').to(device)
    window = torch.hann_window(512).pow(0.5).to(device)

    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Evaluating", leave=False)
        for batch in pbar:
            inputs = batch['input_features'].to(device)
            targets = batch['labels'].to(device) 

            # 🚀 修改 1: 使用 center=True (稳定模式)
            # PyTorch 会自动处理 Padding，不会报错
            inp_spec = torch.stft(inputs, 512, 256, 512, window, center=True, return_complex=False)
            tgt_spec = torch.stft(targets, 512, 256, 512, window, center=True, return_complex=False)

            with torch.amp.autocast('cuda', enabled=device.type == 'cuda'):
                pred_spec, _ = model(inp_spec)
                
                # 计算 Loss (切片跳过前 0.5s)
                # center=True 会多出一点帧数，切片依然有效
                if pred_spec.shape[2] > SKIP_FRAMES:
                    loss = loss_fn(pred_spec[:, :, SKIP_FRAMES:, :], 
                                   tgt_spec[:, :, SKIP_FRAMES:, :])
                else:
                    loss = loss_fn(pred_spec, tgt_spec)
            
            total_loss += loss.item()

            # 3. 还原波形
            pred_spec = pred_spec.float() 
            pred_spec_c = torch.complex(pred_spec[..., 0], pred_spec[..., 1])
            
            # 🚀 修改 2: istft 使用 center=True，并不指定 length
            pred_wav = torch.istft(pred_spec_c, 512, 256, 512, window, center=True)
            
            # 🚀 修改 3: 长度对齐
            # center=True 还原出来的长度通常等于原始长度，或者稍长
            # 我们直接强制裁切到和 targets 一致
            if pred_wav.shape[-1] > targets.shape[-1]:
                pred_wav = pred_wav[..., :targets.shape[-1]]
            elif pred_wav.shape[-1] < targets.shape[-1]:
                pred_wav = torch.nn.functional.pad(pred_wav, (0, targets.shape[-1] - pred_wav.shape[-1]))

            # 4. PESQ 计算 (跳过前 0.5s)
            # 这一步保证了 center=True 带来的开头淡入（Fade-in）不会污染评分
            if pred_wav.shape[-1] > SKIP_SAMPLES:
                pred_wav_eval = pred_wav[..., SKIP_SAMPLES:]
                targets_eval = targets[..., SKIP_SAMPLES:]
            else:
                pred_wav_eval = pred_wav
                targets_eval = targets

            # 归一化
            def normalize_for_pesq(wav):
                return wav / (torch.max(torch.abs(wav)) + 1e-8)

            for i in range(pred_wav_eval.shape[0]):
                p_wav = normalize_for_pesq(pred_wav_eval[i]).detach().cpu().numpy()
                t_wav = normalize_for_pesq(targets_eval[i]).detach().cpu().numpy()
                
                try:
                    pesq_metric.update(torch.from_numpy(p_wav).to(device), 
                                       torch.from_numpy(t_wav).to(device))
                except Exception as e:
                    pass 
            count += 1

    avg_loss = total_loss / count if count > 0 else 0
    try:
        avg_pesq = pesq_metric.compute().item()
        pesq_metric.reset() 
    except:
        avg_pesq = 0.0

    return avg_loss, avg_pesq

# ================= 训练循环 =================
def train_loop(model, train_dl, test_dl, resume_training=True):
    os.makedirs('checkpoints', exist_ok=True)
    
    epochs = 1500
    start_epoch = 0
    warmup_epochs = 3

    # 1. 初始 LR 设置为峰值 1e-3
    optimizer = optim.AdamW(model.parameters(), lr=3e-5, weight_decay=1e-5)
    
    # 2. 前 3 个 epoch 的线性预热 (从 0.1 倍即 1e-4 开始拉升)
    warmup_scheduler = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)
    
    # 3. 剩余 epoch 的余弦退火 (T_max 严格等于剩余轮数)
    cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs - warmup_epochs, eta_min=1e-6)
    
    # 4. 组合调度器：在第 3 个 epoch 节点进行切换
    scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs])
    
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')

    # 权重加载逻辑
    loaded_ckpt = None
    if resume_training:
        ckpt_pesq_path = 'checkpoints/gtcrn_best_loss.pth'
        ckpt_loss_path = 'checkpoints/gtcrn_best_pesq.pth'

        if os.path.exists(ckpt_pesq_path):
            print(f"🔄 检测到高 PESQ 权重，正在加载: {ckpt_loss_path}")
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
    else:
        print("ℹ️ 权重加载关闭，随机初始化训练。")
    if epochs > 0:
        print(f"📊 训练前基准评估...")
        best_loss, best_pesq = evaluate(model, test_dl, device)
        if not loaded_ckpt:
            best_loss, best_pesq = float('inf'), 0.0
        print(f"🌟 当前状态 - Val Loss: {best_loss:.4f}, PESQ: {best_pesq:.3f}")

    print(f"🚀 开始训练 (AMP开启) 设备: {device}")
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

            inp_spec = torch.stft(inputs, 512, 256, 512, window, return_complex=False)
            tgt_spec = torch.stft(targets, 512, 256, 512, window, return_complex=False)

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

        val_loss, val_pesq = evaluate(model, test_dl, device)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"✅ Epoch {epoch+1} | LR: {current_lr:.2e} | Train Loss: {epoch_loss/train_batches:.4f} | Val Loss: {val_loss:.4f} | Val PESQ: {val_pesq:.3f}")
        
        scheduler.step()
        
        save_state = {
            'epoch': epoch, 'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(), 'scaler_state_dict': scaler.state_dict(),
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

# ================= 推理验证 =================
def inference_offline(model, noisy_path, output_path, device):
    wav, sr = sf.read(noisy_path, dtype='float32')
    x = torch.from_numpy(wav).unsqueeze(0).to(device) 
    window = torch.hann_window(512).pow(0.5).to(device)
    x_spec = torch.stft(x, 512, 256, 512, window, return_complex=False)
    
    with torch.no_grad(): y_spec, _ = model(x_spec)
        
    y_spec_c = torch.complex(y_spec[..., 0], y_spec[..., 1])
    y_wav = torch.istft(y_spec_c, 512, 256, 512, window, length=len(wav)).cpu().squeeze().numpy()
    
    y_wav = y_wav / (np.max(np.abs(y_wav)) + 1e-8)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    sf.write(output_path, y_wav, 16000)

def inference_streaming(model, noisy_path, output_path, device):
    wav, sr = sf.read(noisy_path, dtype='float32')
    x = torch.from_numpy(wav).unsqueeze(0).to(device)
    window = torch.hann_window(512).pow(0.5).to(device)
    x_spec = torch.stft(x, 512, 256, 512, window, return_complex=False) 
    
    caches = [c.to(device) for c in get_tcn_initial_cache(batch_size=1, channels=32, freq_dim=32)]
    outputs = []
    
    with torch.no_grad():
        for t in tqdm(range(x_spec.shape[2]), desc="Streaming"):
            frame_in = x_spec[:, :, t:t+1, :]
            frame_out, caches = model(frame_in, caches)
            outputs.append(frame_out)
            
    full_spec = torch.cat(outputs, dim=2) 
    full_spec_c = torch.complex(full_spec[..., 0], full_spec[..., 1])
    y_wav = torch.istft(full_spec_c, 512, 256, 512, window, length=len(wav)).cpu().squeeze().numpy()
    
    y_wav = y_wav / (np.max(np.abs(y_wav)) + 1e-8)
    sf.write(output_path, y_wav, 16000)

if __name__ == "__main__":
    data_files = {
       "train": [f"/root/autodl-tmp/data/audio/VoiceBank-DEMAND-16k/data/train-0000{i}-of-00005.parquet" for i in range(5)],
       "test": ["/root/autodl-tmp/data/audio/VoiceBank-DEMAND-16k/data/test-00000-of-00001.parquet"]
    }
    
    train_dl, test_dl = get_dataloader(data_files)
    model = GTCRN().to(device)
    
    # 【核心开关】是否断点续训
    RESUME_TRAINING = True  # 设置为 True 将自动加载最佳权重继续训练，False 则从头开始训练 
    train_loop(model, train_dl, test_dl, resume_training=RESUME_TRAINING)
    
    # 推理验证
    noisy_file = "test_wavs/origin/185224717065.wav"   
    if os.path.exists(noisy_file) and os.path.exists('checkpoints/gtcrn_best_pesq_all.pth'):
        print("\n🚀 开始最终推理验证...")
        model.load_state_dict(torch.load('checkpoints/gtcrn_best_pesq_all.pth', map_location=device)['model_state_dict'])
        model.eval()
        inference_offline(model, noisy_file, "test_wavs/enh_offline.wav", device)
        inference_streaming(model, noisy_file, "test_wavs/result/185224717065.wav", device)