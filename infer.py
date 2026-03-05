import os
import torch
import librosa
import numpy as np
import torch.nn as nn
import soundfile as sf
from gtcrn import GTCRN  # 保留你自己的模型导入

# ===================== 1. 核心配置（保持不变） =====================
SAMPLE_RATE = 16000  # 音频采样率
N_FFT = 512          # STFT的FFT点数
HOP_LENGTH = 128     # STFT步长
WIN_LENGTH = 512     # STFT窗长
N_MELS = 80          # 可选：如果模型用梅尔频谱则设置

# 模型参数（必须和训练时的GTCRN一致）
INPUT_DIM = N_FFT // 2 + 1  # STFT输出的频率维度
HIDDEN_DIM = 256            # GRU/网络隐藏层维度
OUTPUT_DIM = INPUT_DIM      # 输出维度（和输入频率维度一致）
NUM_LAYERS = 2              # GRU层数

# 推理&保存配置
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_WEIGHT_PATH = "./checkpoints/gtcrn_qat_best.pth"  # 原始QAT权重路径
INPUT_AUDIO_PATH = "output-single_16k_mono.wav"         # 输入音频路径
OUTPUT_AUDIO_PATH = "output_audio.wav"                  # 输出音频路径
# 过滤后模型的保存路径
SAVE_FILTERED_STATE_DICT = "./checkpoints/gtcrn_filtered_state_dict.pth"  # 仅保存权重（推荐）
SAVE_FILTERED_FULL_MODEL = "./checkpoints/gtcrn_filtered_full_model.pth"  # 保存完整模型
SAVE_FILTERED_TORCHSCRIPT = "./checkpoints/gtcrn_filtered_ts.pt"          # 保存TorchScript（部署用）

# 确保保存目录存在
os.makedirs(os.path.dirname(SAVE_FILTERED_STATE_DICT), exist_ok=True)

# ===================== 2. 【核心修正】权重处理工具函数 =====================
def process_qat_state_dict(state_dict):
    """
    修正后的权重处理逻辑：
    1. 过滤掉量化相关的多余键（fake_quant/activation_post_process等）
    2. 移除GRU权重中的gru_module前缀（适配实际模型结构：att_gru.gru_module.xxx → att_gru.xxx）
    """
    processed_dict = {}
    for key, value in state_dict.items():
        # 步骤1：过滤量化相关的多余键
        if any([
            "fake_quant" in key,
            "activation_post_process" in key,
            "scale" in key and "activation" in key,
            "zero_point" in key and "activation" in key
        ]):
            continue  # 跳过量化相关的键
        
        # 步骤2：【核心修正】移除gru_module前缀（反向操作，适配你的模型结构）
        new_key = key
        # 把 "att_gru.gru_module.weight_ih_l0" → "att_gru.weight_ih_l0"
        new_key = new_key.replace(".gru_module.weight_ih_l0", ".weight_ih_l0")
        new_key = new_key.replace(".gru_module.weight_hh_l0", ".weight_hh_l0")
        new_key = new_key.replace(".gru_module.bias_ih_l0", ".bias_ih_l0")
        new_key = new_key.replace(".gru_module.bias_hh_l0", ".bias_hh_l0")
        
        # 兼容原始权重可能的命名（如果有旧的gru_weight_ih_l0格式，也转为标准格式）
        new_key = new_key.replace(".gru_weight_ih_l0", ".weight_ih_l0")
        new_key = new_key.replace(".gru_weight_hh_l0", ".weight_hh_l0")
        new_key = new_key.replace(".gru_bias_ih_l0", ".bias_ih_l0")
        new_key = new_key.replace(".gru_bias_hh_l0", ".bias_hh_l0")
        
        # 保存处理后的键值对
        processed_dict[new_key] = value
    
    return processed_dict

# ===================== 3. 模型保存工具函数（保持不变） =====================
def save_filtered_model(model, processed_state_dict):
    """
    保存过滤后的模型：3种方式，按需选择
    :param model: 加载好干净权重的GTCRN模型（eval模式）
    :param processed_state_dict: 处理后的干净state_dict
    """
    # 方式1：仅保存处理后的State Dict（推荐，占空间最小，灵活度最高）
    torch.save(processed_state_dict, SAVE_FILTERED_STATE_DICT)
    print(f"✅ 过滤后的模型权重已保存至：{SAVE_FILTERED_STATE_DICT}")
    
    # 方式2：保存完整模型（含结构+权重，加载时无需重新定义GTCRN）
    torch.save(model, SAVE_FILTERED_FULL_MODEL)
    print(f"✅ 过滤后的完整模型已保存至：{SAVE_FILTERED_FULL_MODEL}")
    
    # 方式3：导出TorchScript静态图（适配ONNX/TF/TensorRT部署，解决动态维度问题）
    # 构造示例输入（和模型实际输入维度一致：[1, freq, time, 2]）
    dummy_input = torch.randn(1, INPUT_DIM, 100, 2).to(DEVICE)  # time=100为任意合理值
    ts_model = torch.jit.trace(model, dummy_input)
    ts_model.save(SAVE_FILTERED_TORCHSCRIPT)
    print(f"✅ 过滤后的TorchScript模型已保存至：{SAVE_FILTERED_TORCHSCRIPT}")

# ===================== 4. 音频预处理/后处理函数（保持不变） =====================
def preprocess_audio(audio_path, sample_rate=SAMPLE_RATE):
    """
    音频预处理：加载音频 → 转复数STFT谱（实虚部） → 调整维度匹配模型输入
    """
    # 1. 加载音频（单声道）
    audio, sr = librosa.load(audio_path, sr=sample_rate, mono=True)
    # 补零使音频长度为hop_length的整数倍（避免STFT维度不匹配）
    pad_len = (len(audio) // HOP_LENGTH + 1) * HOP_LENGTH - len(audio)
    audio = np.pad(audio, (0, pad_len), mode='constant')
    
    # 2. 计算STFT（复数谱）→ 转为实虚部分离的格式
    stft = librosa.stft(
        audio,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window='hann'
    )
    # 分离幅度和相位（用于后处理）
    mag = np.abs(stft)  # [freq, time] = [INPUT_DIM, seq_len]
    phase = np.angle(stft)  # [freq, time]
    
    # 3. 将复数谱转为实虚部张量（模型期望的输入格式）
    stft_real = np.real(stft)  # 实部 [freq, time]
    stft_imag = np.imag(stft)  # 虚部 [freq, time]
    # 合并实虚部：[freq, time, 2] → 加batch维度 → [1, freq, time, 2]
    spec = np.stack([stft_real, stft_imag], axis=-1)  # [freq, time, 2]
    spec = torch.FloatTensor(spec).unsqueeze(0)  # [1, freq, time, 2]
    
    # 4. 转为模型输入格式（确保维度和模型forward匹配）
    spec = spec.to(DEVICE)
    return spec, mag, phase, audio.shape[0]  # 返回spec（模型输入）、mag/phase（后处理用）、原始长度

def postprocess_audio(pred_spec, phase, original_len):
    """
    音频后处理：模型输出 → 幅度谱 → 合并相位 → ISTFT还原音频
    """
    # 1. 模型输出是[1, freq, time, 2] → 转为复数谱
    pred_spec = pred_spec.squeeze(0).cpu().detach().numpy()  # [freq, time, 2]
    pred_real = pred_spec[..., 0]  # 实部
    pred_imag = pred_spec[..., 1]  # 虚部
    pred_complex = pred_real + 1j * pred_imag  # 复数谱
    
    # 2. 计算幅度谱（或直接用复数谱做ISTFT）
    pred_mag = np.abs(pred_complex)
    # 用原始相位还原音频（保证音质）
    pred_complex = pred_mag * np.exp(1j * phase)
    
    # 3. ISTFT还原音频
    audio = librosa.istft(
        pred_complex,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window='hann'
    )
    # 4. 裁剪回原始长度（去掉补零部分）
    audio = audio[:original_len]
    # 归一化音频（避免音量过大/过小）
    audio = audio / np.max(np.abs(audio))
    return audio

# ===================== 5. 核心推理函数（保持不变） =====================
def infer_audio():
    """
    完整推理流程：加载模型 → 预处理 → 推理 → 后处理 → 保存结果 + 保存过滤后模型
    """
    # 1. 初始化模型（使用你自己导入的GTCRN）
    model = GTCRN().to(DEVICE)
    
    # 2. 加载并处理权重
    checkpoint = torch.load(MODEL_WEIGHT_PATH, map_location=DEVICE)
    model_state_dict = checkpoint['model_state_dict']
    model_state_dict = {k.replace('module.', ''): v for k, v in model_state_dict.items()}
    processed_state_dict = process_qat_state_dict(model_state_dict)
    
    # 3. 宽松加载权重（先加载，后续保存干净权重）
    model.load_state_dict(processed_state_dict, strict=False)
    print("✅ 权重加载成功（宽松模式，仅过滤量化相关键）")
    
    # 4. 模型设为推理模式（必须先设eval，再保存模型！）
    model.eval()
    
    # ===================== 保存过滤后的干净模型 =====================
    save_filtered_model(model, processed_state_dict)
    
    # 5. 音频预处理（获取模型需要的复数谱输入）
    spec_input, mag, phase, original_len = preprocess_audio(INPUT_AUDIO_PATH)
    
    # 6. 执行推理（关闭梯度，加速）
    with torch.no_grad():
        pred_spec = model(spec_input)  # 模型输出[1, freq, time, 2]
    
    # 7. 音频后处理
    output_audio = postprocess_audio(pred_spec, phase, original_len)
    
    # 8. 保存输出音频
    sf.write(OUTPUT_AUDIO_PATH, output_audio, samplerate=SAMPLE_RATE)
    print(f"✅ 推理完成！输出音频已保存至：{OUTPUT_AUDIO_PATH}")
    
    return output_audio

# ===================== 6. 执行推理 =====================
if __name__ == "__main__":
    # 检查权重文件是否存在
    if not os.path.exists(MODEL_WEIGHT_PATH):
        raise FileNotFoundError(f"权重文件不存在：{MODEL_WEIGHT_PATH}")
    # 执行推理（自动触发模型保存）
    infer_audio()