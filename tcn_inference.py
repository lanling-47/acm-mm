import onnxruntime as ort
import torch
import soundfile as sf
import numpy as np
import os
import time
import glob
from tqdm import tqdm

# ================= 配置区域 =================
# 输入音频文件夹 (验证集路径)
INPUT_DIR = "/root/autodl-tmp/fixed_dns_dataset_20k/val/noisy"
# 输出音频文件夹
OUTPUT_DIR = "tcn_inference"
# TCN ONNX 模型路径 (请修改为您实际的模型文件名)
MODEL_PATH = "tcn_inference_1.onnx" 

# 音频参数
SR = 16000
N_FFT = 512
HOP_LEN = 256
WIN_LEN = 512
# ===========================================

class GTCRN_ONNX_Streamer:
    def __init__(self, onnx_path):
        """
        初始化 ONNX 流式推理器
        """
        # 1. 加载 ONNX 模型 (只加载一次)
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        print(f"🚀 Loading ONNX model from: {onnx_path}")
        self.session = ort.InferenceSession(onnx_path, sess_options, providers=['CPUExecutionProvider'])
        
        # 2. 获取输入输出名称
        self.input_names = [node.name for node in self.session.get_inputs()]
        self.output_names = [node.name for node in self.session.get_outputs()]
        
        # 3. 定义缓存结构参数
        self.dilations = [1, 2, 4, 8, 1, 2, 4, 8]
        self.channels = 64  # 32 * 2
        self.freq_dim = 32
        
        # 初始化缓存
        self.reset_cache()

    def reset_cache(self):
        """
        重置缓存 (在处理新文件前调用)
        """
        self.caches = []
        for d in self.dilations:
            # TCN 缓存通常初始化为全0
            c = np.zeros((1, self.channels, 2 * d, self.freq_dim), dtype=np.float32)
            self.caches.append(c)

    def process_frame(self, spec_frame):
        """
        处理单帧频谱
        """
        # 1. 构建输入字典
        ort_inputs = {
            self.input_names[0]: spec_frame
        }
        # 依次填入缓存
        for i, cache in enumerate(self.caches):
            ort_inputs[self.input_names[i+1]] = cache

        # 2. 执行推理
        outputs = self.session.run(self.output_names, ort_inputs)
        
        # 3. 解析输出并更新 Cache
        enhanced_frame = outputs[0]      
        self.caches = outputs[1:] # 更新缓存状态供下一帧使用
        
        return enhanced_frame

def infer_dataset():
    # 1. 检查模型
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 错误：找不到模型文件 {MODEL_PATH}")
        return

    # 2. 准备输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 3. 初始化推理器
    streamer = GTCRN_ONNX_Streamer(MODEL_PATH)

    # 4. 获取文件列表
    files = glob.glob(os.path.join(INPUT_DIR, "*.wav"))
    if len(files) == 0:
        print(f"⚠️ 警告：在 {INPUT_DIR} 中没有找到 .wav 文件")
        return
    
    print(f"📂 准备推理 {len(files)} 个文件...")

    # 预先生成 Torch 窗函数 (避免循环内重复生成)
    window = torch.hann_window(N_FFT).pow(0.5)

    # 全局统计变量
    all_frame_times = []

    for file_path in tqdm(files, desc="Processing"):
        try:
            # === Step 0: 重置缓存 (关键！) ===
            # 每个新文件必须从零状态开始，否则会有上一条音频的残留
            streamer.reset_cache()

            # === Step 1: 读取音频 ===
            wav, sr = sf.read(file_path, dtype='float32')
            if sr != SR:
                # 简单重采样处理，实际建议预处理好数据
                import librosa
                wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)

            # === Step 2: STFT ===
            x_tensor = torch.from_numpy(wav).unsqueeze(0)
            # return_complex=False 返回 [B, F, T, 2]
            stft_out = torch.stft(x_tensor, N_FFT, HOP_LEN, WIN_LEN, window, return_complex=False)
            stft_np = stft_out.numpy()
            
            total_frames = stft_np.shape[2]
            output_frames = []

            # === Step 3: 流式循环 ===
            for t in range(total_frames):
                current_frame = stft_np[:, :, t:t+1, :]
                
                # >>> 计时开始 <<<
                t_start = time.perf_counter()
                
                out_frame = streamer.process_frame(current_frame)
                
                t_end = time.perf_counter()
                # >>> 计时结束 <<<

                all_frame_times.append(t_end - t_start)
                output_frames.append(out_frame)

            # === Step 4: 还原波形 (ISTFT) ===
            full_spec = np.concatenate(output_frames, axis=2)
            full_spec_t = torch.from_numpy(full_spec)
            # 组合复数: [B, F, T, 0] + j*[B, F, T, 1]
            full_spec_c = torch.complex(full_spec_t[..., 0], full_spec_t[..., 1])
            
            enh_wav = torch.istft(full_spec_c, N_FFT, HOP_LEN, WIN_LEN, window, length=len(wav))
            enh_wav = enh_wav.squeeze().numpy()

            # 防爆音归一化
            max_val = np.max(np.abs(enh_wav))
            if max_val > 1.0:
                enh_wav = enh_wav / (max_val + 1e-8)

            # === Step 5: 保存 ===
            basename = os.path.basename(file_path)
            save_path = os.path.join(OUTPUT_DIR, basename)
            sf.write(save_path, enh_wav, SR)

        except Exception as e:
            print(f"\n❌ 处理文件 {file_path} 时出错: {e}")

    # ================= 性能统计报告 =================
    if len(all_frame_times) > 0:
        times_ms = np.array(all_frame_times) * 1000  # 毫秒
        
        # 排除前 5 帧作为 Warmup (ONNX Runtime 初始化开销)
        if len(times_ms) > 5:
            valid_times = times_ms[5:]
        else:
            valid_times = times_ms

        avg_time = np.mean(valid_times)
        max_time = np.max(valid_times)
        min_time = np.min(valid_times)
        
        # 16000Hz, Hop 256 -> 16ms
        frame_duration_ms = (HOP_LEN / SR) * 1000
        rtf = avg_time / frame_duration_ms

        print("\n" + "="*40)
        print(f"📊 TCN 模型性能统计 (共处理 {len(files)} 个文件)")
        print("="*40)
        print(f"⏱️  平均耗时 : {avg_time:.4f} ms / 帧")
        print(f"🚀 最快耗时 : {min_time:.4f} ms")
        print(f"🐢 最慢耗时 : {max_time:.4f} ms")
        print("-" * 40)
        print(f"🎵 帧时长   : {frame_duration_ms:.2f} ms")
        print(f"⚡ RTF      : {rtf:.4f}")
        
        if rtf < 1.0:
            print("✅ 实时达标 (RTF < 1)")
        else:
            print("⚠️ 无法实时 (RTF >= 1)")
        print("="*40)
    else:
        print("\n⚠️ 未产生有效推理数据")

if __name__ == "__main__":
    infer_dataset()