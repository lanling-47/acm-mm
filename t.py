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
from tcn_gtcrn import GTCRN_TCN as GTCRN, get_initial_cache
from loss import HybridLoss 

# --- 配置与环境 ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cache_dir = "/root/autodl-tmp/huggingface_cache"
os.makedirs(cache_dir, exist_ok=True)
os.environ['HF_HOME'] = cache_dir

# --- 数据加载 (保持不变，略微精简) ---
def get_dataloader(data_files):
    # ... (与你原代码一致，此处省略以节省篇幅，直接用) ...
    # 确保 Features 定义正确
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
            c_list.append(torch.tensor(cw)); n_list.append(torch.tensor(nw))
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

# --- 评估函数 ---
def evaluate(model, dataloader):
    model.eval()
    total_loss = 0.0
    count = 0
    loss_fn = HybridLoss().to(device)
    # 统一使用 pow(0.5) 窗
    window = torch.hann_window(512).pow(0.5).to(device)

    with torch.no_grad():
        for batch in dataloader:
            inputs = batch['input_features'].to(device)
            targets = batch['labels'].to(device)

            # STFT (257 points)
            inp_spec = torch.stft(inputs, 512, 256, 512, window, return_complex=False)
            tgt_spec = torch.stft(targets, 512, 256, 512, window, return_complex=False)

            # 推理 (不传 cache -> 自动走因果 Padding)
            pred_spec, _ = model(inp_spec) 

            loss = loss_fn(pred_spec, tgt_spec)
            total_loss += loss.item()
            count += 1
    return total_loss / count if count > 0 else 0

# --- 训练函数 ---
def train_loop(model, train_dl, test_dl):
    os.makedirs('checkpoints', exist_ok=True)
    window = torch.hann_window(512).pow(0.5).to(device)
    loss_fn = HybridLoss().to(device)
    
    # 关键：TCN 学习率建议比 RNN 小，配合 clip_grad_norm
    optimizer = optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    best_loss = float('inf')
    epochs = 20

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        pbar = tqdm(train_dl, desc=f"Epoch {epoch+1}")
        
        for batch in pbar:
            inputs = batch['input_features'].to(device)
            targets = batch['labels'].to(device)

            # STFT
            inp_spec = torch.stft(inputs, 512, 256, 512, window, return_complex=False)
            tgt_spec = torch.stft(targets, 512, 256, 512, window, return_complex=False)

            optimizer.zero_grad()
            
            # Forward (Stream-Aware Training)
            # 输出包含 (enhanced_spec, caches)，训练时只需要前者
            pred_spec, _ = model(inp_spec)
            
            loss = loss_fn(pred_spec, tgt_spec)
            loss.backward()
            
            # 关键：梯度裁剪，防止 TCN 训练不稳定
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            
            optimizer.step()
            epoch_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        # 验证
        val_loss = evaluate(model, test_dl)
        print(f"Epoch {epoch+1} | Train: {epoch_loss/len(train_dl):.4f} | Val: {val_loss:.4f}")
        
        scheduler.step(val_loss)
        
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save({'model_state_dict': model.state_dict()}, 'checkpoints/gtcrn_best.pth')

# --- 推理演示 ---
def run_streaming_inference(model_path, input_wav, output_wav):
    model = GTCRN().to('cpu')
    ckpt = torch.load(model_path, map_location='cpu')
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    
    wav, sr = sf.read(input_wav, dtype='float32')
    # 假设输入是 16k mono
    x = torch.from_numpy(wav)[None, None, :] # (1, 1, L)
    window = torch.hann_window(512).pow(0.5)

    # 初始化缓存
    caches = get_initial_cache(batch_size=1, channels=24, freq_dim=33) # 对应模型定义的通道数
    
    # 简单的流式模拟 (按帧处理)
    # 实际部署时，这里是音频回调函数
    # 1. STFT 得到 (1, 257, T, 2)
    spec = torch.stft(x.squeeze(), 512, 256, 512, window, return_complex=False)
    spec = spec.unsqueeze(0) # (1, 257, T, 2)
    
    outputs = []
    T = spec.shape[2]
    
    with torch.no_grad():
        for t in range(T):
            frame = spec[:, :, t:t+1, :] # (1, 257, 1, 2)
            out_frame, caches = model(frame, caches)
            outputs.append(out_frame)
            
    # 拼接并还原
    full_spec = torch.cat(outputs, dim=2)
    full_spec_c = torch.complex(full_spec[..., 0], full_spec[..., 1])
    out_wav = torch.istft(full_spec_c.squeeze(), 512, 256, 512, window, length=len(wav))
    
    sf.write(output_wav, out_wav.numpy(), sr)
    print(f"Saved: {output_wav}")

if __name__ == "__main__":
    # 配置你的数据路径
    data_files = {
       "train": [f"/root/autodl-tmp/data/audio/VoiceBank-DEMAND-16k/data/train-0000{i}-of-00005.parquet" for i in range(5)],
       "test": ["/root/autodl-tmp/data/audio/VoiceBank-DEMAND-16k/data/test-00000-of-00001.parquet"]
    }
    
    train_dl, test_dl = get_dataloader(data_files)
    model = GTCRN().to(device)
    
    train_loop(model, train_dl, test_dl)
    
    # 测试流式推理
    # run_streaming_inference('checkpoints/gtcrn_best.pth', 'test_wavs/mix.wav', 'test_wavs/enh.wav')