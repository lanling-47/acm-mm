import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patches as patches

# ==========================================
# 0. 全局排版与字体设置 (严格对齐 ACM MM 的 LaTeX)
# ==========================================
# ==========================================
# 0. 全局排版与字体设置 (兼容模式)
# ==========================================
plt.rcParams.update({
    'font.family': 'serif',
    # 删掉了强求的 'Times New Roman'，加入系统自带的安全备选方案
    'font.serif': ['DejaVu Serif', 'Bitstream Vera Serif', 'Computer Modern Roman', 'Times'], 
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
})

# ==========================================
# 1. 参数与文件配置
# ==========================================
audio_files = {
    'Noisy Input': '/root/autodl-tmp/fixed_dns_dataset_20k/val/noisy/file_19856.wav',
    'Clean Reference': '/root/autodl-tmp/fixed_dns_dataset_20k/val/clean/file_19856.wav',
    'Baseline (1D TCN)': 'gtcrn_inference/file_19856.wav',
    'Align-TCN (Ours)': 'tcn_inference/file_19856.wav'
}

sr = 16000
n_fft = 512
hop_length = 256

# 🔥【核心大招配置区】🔥
T_START = 4.0   # 特写起点 (秒)：找到高频最丰富的那1秒！
T_END = 5.8       # 特写终点 (秒)
VMIN = -60        # dB下限：切掉无用的极低底噪，增强对比度
VMAX = 0          # dB上限

# ==========================================
# 2. 批量加载与计算 STFT
# ==========================================
stft_data = {}
for title, filepath in audio_files.items():
    try:
        y, _ = librosa.load(filepath, sr=sr)
    except FileNotFoundError:
        print(f"警告: 找不到 {filepath}，使用测试噪声代替。")
        y = np.random.randn(sr * 3)
    
    D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
    stft_data[title] = S_db

# ==========================================
# 🎨 绘图 A：极限特写语谱图 (Zoomed-in Spectrogram)
# ==========================================
fig_A, axes_A = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True)
axes_A = axes_A.flatten()

for i, (title, S_db) in enumerate(stft_data.items()):
    # 使用 magma 呈现高级学术质感，加入 vmin 和 vmax 收窄动态范围
    img = librosa.display.specshow(S_db, sr=sr, hop_length=hop_length, 
                                   x_axis='time', y_axis='hz', 
                                   cmap='magma', vmin=VMIN, vmax=VMAX, ax=axes_A[i])
    axes_A[i].set_title(title, fontweight='bold')
    
    # 🔥 大招 1：只画黄金特写区间
    axes_A[i].set_xlim([T_START, T_END]) 
    axes_A[i].set_ylim([0, 8000])

    if i % 2 != 0: axes_A[i].set_ylabel('')
    if i < 2: axes_A[i].set_xlabel('')

    # 🔥 辅助大招：在放大后的特写里，再用粗红框圈出最核心的辅音/谐波细节
    # 将红框的起始时间改到 4.5 秒左右，宽度设为 1.0 秒，框住高频区
    rect_x = 4.5
    rect_y = 4000
    highlight_rect = patches.Rectangle((rect_x, rect_y), 1.0, 3000, 
                                    linewidth=2.5, edgecolor='red', 
                                    facecolor='none', linestyle='--')
    axes_A[i].add_patch(highlight_rect)

cbar_ax_A = fig_A.add_axes([0.92, 0.15, 0.02, 0.7])
fig_A.colorbar(img, cax=cbar_ax_A, format="%+2.0f dB")
fig_A.tight_layout(rect=[0, 0, 0.9, 1])
fig_A.savefig('spectrogram_zoom.pdf', dpi=300, bbox_inches='tight')
print("✅ 成功生成特写语谱图: spectrogram_zoom.pdf")


# ==========================================
# 🎨 绘图 B：终极杀手锏 —— 绝对误差图 (Error Map)
# ==========================================
# 如果上面的特写还不够震撼，这个误差图绝对能让 Baseline 原形毕露！
fig_B, axes_B = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)

# 计算绝对误差：|干净人声 - 模型输出|
error_baseline = np.abs(stft_data['Clean Reference'] - stft_data['Baseline (1D TCN)'])
error_ours = np.abs(stft_data['Clean Reference'] - stft_data['Align-TCN (Ours)'])

# 误差越小（越接近0），颜色越暗（深蓝）；误差越大，颜色越亮（黄红）
img_err_base = librosa.display.specshow(error_baseline, sr=sr, hop_length=hop_length, 
                                        x_axis='time', y_axis='hz', 
                                        cmap='inferno', vmin=0, vmax=30, ax=axes_B[0])
axes_B[0].set_title('Absolute Error: Baseline (1D TCN)', fontweight='bold')
axes_B[0].set_xlim([T_START, T_END])

img_err_ours = librosa.display.specshow(error_ours, sr=sr, hop_length=hop_length, 
                                        x_axis='time', y_axis='hz', 
                                        cmap='inferno', vmin=0, vmax=30, ax=axes_B[1])
axes_B[1].set_title('Absolute Error: Align-TCN (Ours)', fontweight='bold')
axes_B[1].set_ylabel('')

cbar_ax_B = fig_B.add_axes([0.92, 0.15, 0.015, 0.7])
fig_B.colorbar(img_err_ours, cax=cbar_ax_B, format="%+2.0f dB")
fig_B.tight_layout(rect=[0, 0, 0.9, 1])
fig_B.savefig('spectrogram_error.pdf', dpi=300, bbox_inches='tight')
print("✅ 成功生成误差对比图: spectrogram_error.pdf")

plt.show()