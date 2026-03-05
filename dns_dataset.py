import os
import glob
import random
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

class DNSDynamicMixDataset(Dataset):
    def __init__(self, clean_dir, noise_dir, target_length_s=4.0, sr=16000, snr_range=(0, 15)):
        self.sr = sr
        self.target_length = int(target_length_s * sr) # 4秒 = 64000 采样点
        self.snr_range = snr_range
        
        print("🔍 正在扫描 DNS3 音频文件...")
        # 递归扫描所有 wav 文件
        self.clean_files = glob.glob(os.path.join(clean_dir, '**', '*.wav'), recursive=True)
        self.noise_files = glob.glob(os.path.join(noise_dir, '**', '*.wav'), recursive=True)
        
        print(f"✅ 找到 {len(self.clean_files)} 条纯净普通话，{len(self.noise_files)} 条环境噪声")

    def __len__(self):
        # 一个 Epoch 的大小由干净语音的数量决定
        return 5000
        
    def _read_random_crop(self, file_path):
        """极速读取：只从硬盘抽 4 秒，不全读进内存"""
        try:
            info = sf.info(file_path)
            total_frames = info.frames
            
            if total_frames <= self.target_length:
                # 不够 4 秒，重复拼接填满
                audio, _ = sf.read(file_path, dtype='float32')
                while len(audio) < self.target_length:
                    audio = np.concatenate([audio, audio])
                audio = audio[:self.target_length]
            else:
                # 够长，随机找个起点截取 4 秒
                start_frame = random.randint(0, total_frames - self.target_length)
                audio, _ = sf.read(file_path, frames=self.target_length, start=start_frame, dtype='float32')
                
            if len(audio.shape) > 1:
                audio = audio[:, 0] # 强制转单声道
            return audio
        except Exception as e:
            return np.zeros(self.target_length, dtype=np.float32)

    def __getitem__(self, idx):
        # 1. 获取干净普通话
        clean_audio = self._read_random_crop(self.clean_files[idx])
        
        # 2. 随机抽一个噪声
        noise_idx = random.randint(0, len(self.noise_files) - 1)
        noise_audio = self._read_random_crop(self.noise_files[noise_idx])
        
        # 3. 计算 RMS 能量
        clean_rms = np.sqrt(np.mean(clean_audio**2) + 1e-8)
        noise_rms = np.sqrt(np.mean(noise_audio**2) + 1e-8)
        
        # 4. 动态信噪比混合
        snr = random.uniform(self.snr_range[0], self.snr_range[1])
        if noise_rms > 0:
            snr_scalar = 10 ** (snr / 20.0)
            noise_scale = clean_rms / (snr_scalar * noise_rms)
            scaled_noise = noise_audio * noise_scale
        else:
            scaled_noise = noise_audio
            
        noisy_audio = clean_audio + scaled_noise
        
        # 5. 防爆音归一化
        max_amp = np.max(np.abs(noisy_audio))
        if max_amp > 0.99:
            scale_down = 0.99 / max_amp
            noisy_audio *= scale_down
            clean_audio *= scale_down 
            
        return {
            'input_features': torch.from_numpy(noisy_audio),
            'labels': torch.from_numpy(clean_audio)
        }