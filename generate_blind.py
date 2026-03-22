import os
import glob
import random
import soundfile as sf
import numpy as np
from tqdm import tqdm
import torch

# ================= 配置区域 =================
# 输入路径 (请根据你的实际路径修改)
CLEAN_DIR = "/root/autodl-tmp/DNS-Challenge/datasets/datasets/clean/mandarin_speech"
NOISE_DIR = "/root/autodl-tmp/DNS-Challenge/datasets/datasets/noise"

# 输出路径
OUTPUT_DIR = "./dns"

# 生成数量
NUM_SAMPLES = 1000

# 音频长度 (秒)
DURATION = 8.0 
SR = 16000

# 信噪比范围 (dB)
SNR_RANGE = (0, 15)
# ===========================================

def get_files(directory, ext="*.wav"):
    return glob.glob(os.path.join(directory, "**", ext), recursive=True)

def read_audio(file_path, target_len):
    """读取并随机裁剪/填充音频到指定长度"""
    try:
        info = sf.info(file_path)
        total_frames = info.frames
        
        if total_frames <= 0: return None
        
        # 随机读取逻辑
        if total_frames <= target_len:
            # 如果音频短，循环填充
            audio, _ = sf.read(file_path, dtype='float32')
            if len(audio) == 0: return None
            repeats = (target_len // len(audio)) + 1
            audio = np.tile(audio, repeats)[:target_len]
        else:
            # 如果音频长，随机截取
            start_frame = random.randint(0, total_frames - target_len)
            audio, _ = sf.read(file_path, frames=target_len, start=start_frame, dtype='float32')
            
        # 确保单声道
        if len(audio.shape) > 1:
            audio = audio[:, 0]
            
        return audio
    except Exception as e:
        # print(f"Error reading {file_path}: {e}")
        return None

def mix_audio(clean, noise, snr_db):
    """混合语音和噪声"""
    clean_rms = np.sqrt(np.mean(clean**2) + 1e-8)
    noise_rms = np.sqrt(np.mean(noise**2) + 1e-8)
    
    if noise_rms == 0:
        return clean

    # 计算目标噪声响度
    snr_scalar = 10 ** (snr_db / 20.0)
    target_noise_rms = clean_rms / snr_scalar
    
    # 缩放噪声
    noise_scaled = noise * (target_noise_rms / noise_rms)
    
    # 混合
    noisy = clean + noise_scaled
    
    # 防爆音归一化 (Peak Normalization)
    max_amp = np.max(np.abs(noisy))
    if max_amp > 0.99:
        noisy = noisy * (0.99 / max_amp)
        
    return noisy

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("🔍 正在扫描源文件...")
    clean_files = get_files(CLEAN_DIR)
    noise_files = get_files(NOISE_DIR)
    
    if len(clean_files) == 0 or len(noise_files) == 0:
        print("❌ 错误：未找到源文件，请检查 CLEAN_DIR 和 NOISE_DIR 路径！")
        return

    print(f"✅ 纯净语音: {len(clean_files)} 条")
    print(f"✅ 噪声数据: {len(noise_files)} 条")
    print(f"🚀 开始生成 {NUM_SAMPLES} 条盲测数据到 {OUTPUT_DIR} ...")

    target_len_samples = int(DURATION * SR)
    
    count = 0
    pbar = tqdm(total=NUM_SAMPLES)
    
    while count < NUM_SAMPLES:
        # 1. 随机选择文件
        clean_f = random.choice(clean_files)
        noise_f = random.choice(noise_files)
        
        # 2. 读取音频
        clean_wav = read_audio(clean_f, target_len_samples)
        noise_wav = read_audio(noise_f, target_len_samples)
        
        if clean_wav is None or noise_wav is None:
            continue
            
        # 3. 随机混合
        snr = random.uniform(SNR_RANGE[0], SNR_RANGE[1])
        mixed_wav = mix_audio(clean_wav, noise_wav, snr)
        
        # 4. 保存文件 (命名格式: blind_0001.wav)
        out_name = f"blind_{count+1:04d}.wav"
        out_path = os.path.join(OUTPUT_DIR, out_name)
        
        sf.write(out_path, mixed_wav, SR)
        
        count += 1
        pbar.update(1)
        
    pbar.close()
    print(f"\n🎉 生成完毕！所有文件已保存在: {os.path.abspath(OUTPUT_DIR)}")

if __name__ == "__main__":
    main()