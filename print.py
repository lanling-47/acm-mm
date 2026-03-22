import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patches as patches

# --- 1. 全局字体与排版设置 (满足 ACM MM 规范) ---
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'font.size': 10,
    'axes.labelsize': 12,
    'axes.titlesize': 12,
})

# --- 2. 加载音频数据 ---
# 请替换为你真实的 wav 文件路径
audio_files = {
    'Noisy Input': '/root/autodl-tmp/fixed_dns_dataset_20k/val/noisy/file_19856.wav',
    'Clean Reference': '/root/autodl-tmp/fixed_dns_dataset_20k/val/clean/file_19856.wav',
    'Baseline (1D TCN)': 'gtcrn_inference/file_19856.wav',
    'Align-TCN (Ours)': 'tcn_inference/file_19856.wav'
}
sr = 16000 # 统一采样率
n_fft = 512
hop_length = 256

fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True)
axes = axes.flatten()

# --- 3. 核心绘图循环 ---
for i, (title, filepath) in enumerate(audio_files.items()):
    try:
        y, _ = librosa.load(filepath, sr=sr)
    except FileNotFoundError:
        # 如果你现在没有音频，这里会生成伪造的测试噪声，方便你预览排版
        y = np.random.randn(sr * 3) 

    # 计算 STFT 并转换为 dB
    D = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)

    # 绘制语谱图 (使用 magma 或 viridis 这种高级科研配色，绝不要用 jet)
    img = librosa.display.specshow(S_db, sr=sr, hop_length=hop_length, 
                                   x_axis='time', y_axis='hz', 
                                   cmap='magma', ax=axes[i])
    axes[i].set_title(title, fontweight='bold')
    
    # 隐藏除了左边和下边之外的刻度标签，让界面更清爽
    if i % 2 != 0:
        axes[i].set_ylabel('')
    if i < 2:
        axes[i].set_xlabel('')

    # --- 4. 杀手锏：画红框高亮高频细节区域 ---
    # 假设高频细节在 1.0秒 到 1.5秒之间，频率在 4000Hz 到 7000Hz 之间
    # 你需要根据你真实的音频内容，调整这些坐标值！
    highlight_rect = patches.Rectangle((4.5, 4000), 1, 3500, 
                                       linewidth=1.5, edgecolor='red', 
                                       facecolor='none', linestyle='--')
    axes[i].add_patch(highlight_rect)

# 添加全局 Colorbar
cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
fig.colorbar(img, cax=cbar_ax, format="%+2.0f dB")

plt.tight_layout(rect=[0, 0, 0.9, 1]) # 留出 colorbar 的位置

# --- 5. 导出矢量图 ---
plt.savefig('spectrogram_comparison.pdf', dpi=300, bbox_inches='tight', format='pdf')
plt.show()