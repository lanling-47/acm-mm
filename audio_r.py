import soundfile as sf
import os

def check_audio_info(file_path):
    if not os.path.exists(file_path):
        print(f"❌ 文件不存在: {file_path}")
        return

    try:
        # sf.info 只读取头部信息，速度极快，不需要加载整个音频
        info = sf.info(file_path)
        
        print(f"📂 文件名: {os.path.basename(file_path)}")
        print(f"   ├─ 采样率 (SR): {info.samplerate} Hz")
        print(f"   ├─ 声道数 (Ch): {info.channels}")
        print(f"   ├─ 时长: {info.duration:.2f} 秒")
        print(f"   └─ 格式: {info.format} / {info.subtype}")
        
        # 针对你的模型的警告逻辑
        if info.samplerate != 16000:
            print("   ⚠️ 警告: 采样率不是 16000Hz！模型推理会出错！")
        if info.channels != 1:
            print("   ⚠️ 警告: 不是单声道！相位问题会导致机械音！")
            
    except Exception as e:
        print(f"❌ 读取错误: {e}")

# 使用示例
check_audio_info("test_wavs/origin/185568433713.wav")