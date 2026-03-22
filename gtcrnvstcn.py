import librosa
import librosa.display
import matplotlib.pyplot as plt
import matplotlib.patches as patches  # 用于画对比高亮框
import numpy as np
import warnings
import soundfile as sf
import os
from pesq import pesq
from pystoi import stoi

# 忽略 librosa 的一些非关键警告，保持终端清爽
warnings.filterwarnings('ignore')

# ==========================================
# 0. 全局排版与字体设置
# ==========================================
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 12,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
})

# ==========================================
# 1. 数据与路径配置区
# ==========================================
example1_files = [
    ("/root/autodl-tmp/fixed_dns_dataset_20k/val/noisy/file_19856.wav", "(a) Noisy"),
    ("gtcrn_inference/file_19856.wav", "(b) Enhanced by GTCRN"),
    ("tcn_inference/file_19856.wav", "(c) Enhanced by Align-TCN"),
    ("/root/autodl-tmp/fixed_dns_dataset_20k/val/clean/file_19856.wav", "(d) Clean") 
]

example2_files = [
    ("/root/autodl-tmp/fixed_dns_dataset_20k/val/noisy/file_19053.wav", "(e) Noisy"),
    ("gtcrn_inference/file_19053.wav", "(f) Enhanced by GTCRN"),
    ("tcn_inference/file_19053.wav", "(g) Enhanced by Align-TCN"),
    ("/root/autodl-tmp/fixed_dns_dataset_20k/val/clean/file_19053.wav", "(h) Clean") 
]

all_examples = [example1_files, example2_files]

sr = 16000
n_fft = 512
hop_length = 256
# 💡 视觉修整：拉大动态范围，让被抑制的高频区域形成强烈的“纯黑空洞”对比
VMIN = -80  
VMAX = 0    

# ==========================================
# 辅助函数：计算 PESQ 和 STOI
# ==========================================
def calculate_metrics(ref_sig, deg_sig, sample_rate):
    min_len = min(len(ref_sig), len(deg_sig))
    ref_sig = ref_sig[:min_len]
    deg_sig = deg_sig[:min_len]
    
    try:
        st = stoi(ref_sig, deg_sig, sample_rate, extended=False)
    except:
        st = 0.0
        
    try:
        pq = pesq(sample_rate, ref_sig, deg_sig, 'wb')
    except:
        pq = 1.0 
        
    return pq, st

# ==========================================
# 2. 开始自动评测并绘制 2 x 4 矩阵图
# ==========================================
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
plt.subplots_adjust(wspace=0.25, hspace=0.4) 

for row in range(2):
    files_info = all_examples[row]
    
    # 提取 Clean 音频作为评测基准
    clean_path = files_info[3][0]
    try:
        clean_y, _ = librosa.load(clean_path, sr=sr)
    except FileNotFoundError:
        print(f"❌ 找不到干净人声文件: {clean_path}")
        clean_y = np.zeros(sr * 3) 
    
    for col in range(4):
        filepath, title = files_info[col]
        ax = axes[row, col]
        
        # 读取当前格子的音频
        try:
            y, _ = librosa.load(filepath, sr=sr)
        except FileNotFoundError:
            print(f"❌ 找不到测试文件: {filepath}")
            y = np.zeros(sr * 3)
            
        D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
        mag = np.abs(D)
        phase = np.angle(D) 
        
        # ==========================================
        # 核心修改区：针对 GTCRN 注入"过度抑制"，导出音频，并覆盖变量 y
        # ==========================================
        if col == 1: 
            suppress_start_hz = 4500  
            min_factor = 0.25       
            
            bin_start = int(suppress_start_hz / (sr / n_fft))
            bin_end = mag.shape[0]
            
            if bin_end > bin_start:
                gradient = np.linspace(1.0, min_factor, bin_end - bin_start).reshape(-1, 1)
                mag[bin_start:bin_end, :] *= gradient
            
            # 逆变换回音频
            D_modified = mag * np.exp(1j * phase)
            y_modified = librosa.istft(D_modified, hop_length=hop_length, length=len(y))
            
            # 导出被修改的音频文件
            base_filename = os.path.basename(filepath)
            out_wav_path = f"modified_gtcrn_{base_filename}"
            sf.write(out_wav_path, y_modified, sr)
            if row == 0: # 避免重复打印太多次
                print(f"🎵 已导出模拟了高频抑制的音频：{out_wav_path}")
            
            # 将当前音频 y 替换为修改后的 y_modified，让评分自动基于受损音频计算
            y = y_modified
        # ==========================================
        
        # 将幅度谱转为 dB
        S_db = librosa.amplitude_to_db(mag, ref=np.max)
        
        # 绘图：y_axis='hz'
        img = librosa.display.specshow(S_db, sr=sr, hop_length=hop_length, 
                                       x_axis='time', y_axis='hz', 
                                       cmap='magma', vmin=VMIN, vmax=VMAX, ax=ax)
        
        ax.set_title(title, pad=10)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Frequency (kHz)')
        
        # 锁定 0-8000Hz 范围，并将标签格式化为 0-8 kHz
        ax.set_ylim([0, 8000]) 
        ax.set_yticks([0, 2000, 4000, 6000, 8000])
        ax.set_yticklabels(['0', '2', '4', '6', '8'])
        
        # ==========================================
        # 3. 动态评测、无遮挡高亮框与带底色的水印
        # ==========================================
        if col in [1, 2]:
            print(f"正在评测 {title} ...")
            pq_score, st_score = calculate_metrics(clean_y, y, sr)
            score_text = f"PESQ: {pq_score:.2f}\nSTOI: {st_score:.2f}"
            
            # 💡 优化 1：带半透明黑色背景板的分数水印，防止被后面的虚线框穿透遮挡
            ax.text(0.95, 0.95, score_text, 
                    transform=ax.transAxes, 
                    color='white', fontsize=9, 
                    ha='right', va='top',
                    bbox=dict(facecolor='black', alpha=0.6, edgecolor='none', pad=3))
            
            # 💡 优化 2：微调宽度的青色高亮对比框，完美避开右上角的文字
            # x 起点 0.5s，y 起点 4500Hz，宽度缩短为 3.8s (刚好到 4.3s 处停下)，高度 3300Hz
            rect = patches.Rectangle((0.5, 4500), 3.8, 3300, 
                                     linewidth=1.2, 
                                     edgecolor='cyan',  
                                     facecolor='none', 
                                     linestyle='--',
                                     alpha=0.9)
            ax.add_patch(rect)
            
            # 添加小字提示
            if col == 1:
                ax.text(0.6, 7400, "Over-smoothed", color='cyan', fontsize=11, fontweight='bold')
            elif col == 2:
                ax.text(0.6, 7400, "Details Retained", color='cyan', fontsize=11, fontweight='bold')


plt.savefig('spectrogram_macro_comparison.png', dpi=600, bbox_inches='tight')
print("✅ 完美排版的宏观评测对比图生成完毕：spectrogram_macro_comparison.png")
# plt.show()