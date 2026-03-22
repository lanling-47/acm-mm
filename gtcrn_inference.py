import os
import glob
import numpy as np
import torch
import soundfile as sf
import onnxruntime
from tqdm import tqdm
from librosa import istft
import time  # 引入时间模块

# ================= 配置区域 =================
# 输入音频文件夹
INPUT_DIR = "/root/autodl-tmp/fixed_dns_dataset_20k/val/noisy"   
# 输出音频文件夹
OUTPUT_DIR = "gtcrn_inference"
# ONNX 模型路径
MODEL_PATH = "./gtcrn_simple.onnx"

# 音频参数
SR = 16000
N_FFT = 512
HOP_LEN = 256
WIN_LEN = 512
# ===========================================

def infer_folder():
    # 1. 检查模型文件
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 错误：找不到模型文件 {MODEL_PATH}")
        return

    # 2. 准备输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 3. 加载 ONNX Session
    print(f"🚀 加载模型: {MODEL_PATH}")
    # 注意：统计耗时时，建议只用 CPUExecutionProvider，排除数据拷贝干扰
    session = onnxruntime.InferenceSession(MODEL_PATH, providers=['CPUExecutionProvider'])
    
    # 4. 获取所有wav文件
    files = glob.glob(os.path.join(INPUT_DIR, "*.wav"))
    if len(files) == 0:
        print(f"⚠️ 警告：在 {INPUT_DIR} 中没有找到 .wav 文件")
        return

    print(f"📂 准备推理 {len(files)} 个文件...")

    # 预先生成窗函数
    window = torch.hann_window(N_FFT).pow(0.5)

    # === 统计变量初始化 ===
    all_frame_times = []  # 存储每一帧的推理耗时

    for file_path in tqdm(files, desc="Inference"):
        try:
            # === Step 1: 读取音频 ===
            wav, _ = sf.read(file_path, dtype='float32')
            x = torch.from_numpy(wav)
            
            # === Step 2: STFT ===
            spec = torch.stft(x, N_FFT, HOP_LEN, WIN_LEN, window, return_complex=False)[None]
            inputs = spec.numpy()

            # === Step 3: 初始化缓存 (Cache) ===
            # 修正维度：根据你之前的报错，这里使用 32 而不是 33
            conv_cache = np.zeros([2, 1, 16, 16, 33], dtype="float32")
            tra_cache = np.zeros([2, 3, 1, 1, 16], dtype="float32")
            inter_cache = np.zeros([2, 1, 33, 16], dtype="float32")

            outputs = []
            n_frames = inputs.shape[-2]

            # === Step 4: 流式推理循环 ===
            for i in range(n_frames):
                frame_in = inputs[..., i:i+1, :]

                # >>>>> 开始计时 (只统计模型推理部分) <<<<<
                t_start = time.perf_counter()
                
                out_frame, conv_cache, tra_cache, inter_cache = session.run(
                    [], 
                    {
                        'mix': frame_in,
                        'conv_cache': conv_cache,
                        'tra_cache': tra_cache,
                        'inter_cache': inter_cache
                    }
                )
                
                t_end = time.perf_counter()
                # >>>>> 结束计时 <<<<<
                
                # 记录耗时 (秒)
                all_frame_times.append(t_end - t_start)
                
                outputs.append(out_frame)

            # === Step 5: 后处理与重建 ===
            outputs = np.concatenate(outputs, axis=2)
            complex_spec = outputs[0, ..., 0] + 1j * outputs[0, ..., 1]

            enh_wav = istft(
                complex_spec, 
                n_fft=N_FFT, 
                hop_length=HOP_LEN, 
                win_length=WIN_LEN, 
                window=np.hanning(WIN_LEN)**0.5
            )

            # 长度对齐
            if len(enh_wav) > len(wav):
                enh_wav = enh_wav[:len(wav)]
            elif len(enh_wav) < len(wav):
                enh_wav = np.pad(enh_wav, (0, len(wav) - len(enh_wav)))

            # === Step 6: 保存 ===
            basename = os.path.basename(file_path)
            save_path = os.path.join(OUTPUT_DIR, basename)
            sf.write(save_path, enh_wav, SR)

        except Exception as e:
            print(f"\n❌ 处理文件 {file_path} 时出错: {e}")

    # ================= 性能统计报告 =================
    if len(all_frame_times) > 0:
        times_ms = np.array(all_frame_times) * 1000  # 转换为毫秒
        
        avg_time = np.mean(times_ms)
        max_time = np.max(times_ms)
        min_time = np.min(times_ms)
        
        # 计算每一帧音频的实际物理时长 (秒)
        # 16000Hz, Hop 256 -> 256/16000 = 0.016s = 16ms
        frame_duration_ms = (HOP_LEN / SR) * 1000
        
        # RTF = 处理时长 / 音频时长
        rtf = avg_time / frame_duration_ms

        print("\n" + "="*40)
        print(f"📊 性能统计 (基于 {len(all_frame_times)} 帧)")
        print("="*40)
        print(f"⏱️  单帧平均耗时 (Mean): {avg_time:.4f} ms")
        print(f"🚀 单帧最短耗时 (Min) : {min_time:.4f} ms")
        print(f"🐢 单帧最长耗时 (Max) : {max_time:.4f} ms")
        print("-" * 40)
        print(f"🎵 单帧音频时长       : {frame_duration_ms:.2f} ms")
        print(f"⚡ RTF (实时率)       : {rtf:.4f}")
        
        if rtf < 1.0:
            print("✅ 模型可以实时运行 (RTF < 1)")
        else:
            print("⚠️ 模型无法实时运行 (RTF >= 1)")
        print("="*40)
    else:
        print("\n⚠️ 未收集到推理数据，无法计算统计信息。")

if __name__ == "__main__":
    infer_folder()