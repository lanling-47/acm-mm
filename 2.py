import os
import io
import soundfile as sf
from datasets import load_dataset, Features, Value

def extract_sample_audios(parquet_file, output_dir="pdf", num_samples=2):
    """
    从 parquet 数据集中抽取 clean 和 noisy 音频对并保存到指定文件夹
    """
    # 1. 创建目标文件夹
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. 定义与你数据一致的 Features
    features = Features({
        'id': Value('string'),
        'clean': {'bytes': Value('binary'), 'path': Value('string')},
        'noisy': {'bytes': Value('binary'), 'path': Value('string')}
    })
    
    # 3. 加载数据集 (这里直接加载 test 就可以，速度比较快)
    print(f"📁 正在加载数据集并准备抽取 {num_samples} 对音频...")
    dataset = load_dataset("parquet", data_files={"test": [parquet_file]}, features=features, split="test")
    
    # 4. 遍历并抽取前 num_samples 个
    for i in range(min(num_samples, len(dataset))):
        sample = dataset[i]
        
        # 通过 io.BytesIO 将二进制字节流转为音频数据
        clean_wav, sr_clean = sf.read(io.BytesIO(sample['clean']['bytes']), dtype='float32')
        noisy_wav, sr_noisy = sf.read(io.BytesIO(sample['noisy']['bytes']), dtype='float32')
        
        # 构造保存路径
        clean_path = os.path.join(output_dir, f"sample_{i+1}_clean.wav")
        noisy_path = os.path.join(output_dir, f"sample_{i+1}_noisy.wav")
        
        # 使用 soundfile 写入到 pdf 文件夹
        sf.write(clean_path, clean_wav, sr_clean)
        sf.write(noisy_path, noisy_wav, sr_noisy)
        
        print(f"✅ 成功抽取第 {i+1} 对: ")
        print(f"   -> {clean_path}")
        print(f"   -> {noisy_path}")

if __name__ == "__main__":
    # 使用你代码里的 test parquet 路径
    test_parquet_path = "/root/autodl-tmp/data/audio/VoiceBank-DEMAND-16k/data/test-00000-of-00001.parquet"
    
    # 执行抽取，保存到 pdf 文件夹，抽取 2 个
    extract_sample_audios(test_parquet_path, output_dir="pdf", num_samples=2)