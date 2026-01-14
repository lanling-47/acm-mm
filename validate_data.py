import pandas as pd
import soundfile as sf
import io
from tqdm import tqdm

def validate_audio_dataset(parquet_path: str, target_samplerate: int = 16000):
    """
    验证 Parquet 格式的音频数据集。

    验证内容包括：
    1. 检查是否存在缺失值 ('id', 'clean', 'noisy')。
    2. 检查 'clean' 和 'noisy' 音频的采样率是否都等于 target_samplerate。

    Args:
        parquet_path (str): Parquet 文件的路径。
        target_samplerate (int): 目标采样率，默认为 16000。

    Returns:
        bool: 如果数据集通过所有验证，则返回 True，否则返回 False。
    """
    print(f"--- 开始验证数据集: {parquet_path} ---")
    
    try:
        # 使用 Pandas 读取 Parquet 文件
        df = pd.read_parquet(parquet_path)
        print(f"成功读取文件，共 {len(df)} 条记录。")
        print("DataFrame 前5行概览:")
        print(df.head())
    except Exception as e:
        print(f"错误：无法读取 Parquet 文件: {e}")
        return False

    # --- 1. 检查缺失值 ---
    print("\n--- 步骤 1: 检查缺失值 ---")
    required_columns = ['id', 'clean', 'noisy']
    
    # 检查列是否存在
    if not all(col in df.columns for col in required_columns):
        print(f"错误：缺少必要的列。需要 {required_columns}，但只找到 {list(df.columns)}")
        return False
        
    # 检查每列是否有空值 (NaN, None, etc.)
    missing_values = df[required_columns].isnull().sum()
    if missing_values.any():
        print("错误：发现缺失值！")
        print(missing_values[missing_values > 0])
        return False
    else:
        print("通过：所有必要的列 ('id', 'clean', 'noisy') 均无缺失值。")

    # --- 2. 检查采样率 ---
    print(f"\n--- 步骤 2: 检查所有音频的采样率是否为 {target_samplerate} Hz ---")
    
    mismatched_samplerate_records = []
    
    # 使用 tqdm 创建一个进度条，方便监控大型文件的处理进度
    # df.iterrows() 会返回 (index, Series) 的元组
    for index, row in tqdm(df.iterrows(), total=df.shape[0], desc="正在验证采样率"):
        try:
            # --- 验证 'clean' 音频 ---
            # 从 DataFrame 中提取 bytes 数据
            # 注意：数据可能被包裹在一个字典里，如 {'bytes': b'...'}
            # 我们需要根据实际情况提取
            clean_bytes = row['clean']['bytes'] if isinstance(row['clean'], dict) else row['clean']
            
            # 使用 io.BytesIO 将 bytes 包装成内存文件对象
            clean_file_obj = io.BytesIO(clean_bytes)
            
            # 使用 soundfile 读取采样率，但不需要读取整个音频数据
            # sf.info() 是一个更高效的方式，因为它只读取元数据头部
            clean_info = sf.info(clean_file_obj)
            
            if clean_info.samplerate != target_samplerate:
                mismatched_samplerate_records.append({
                    "id": row['id'],
                    "column": "clean",
                    "found_samplerate": clean_info.samplerate,
                    "expected_samplerate": target_samplerate
                })

            # --- 验证 'noisy' 音频 ---
            noisy_bytes = row['noisy']['bytes'] if isinstance(row['noisy'], dict) else row['noisy']
            noisy_file_obj = io.BytesIO(noisy_bytes)
            noisy_info = sf.info(noisy_file_obj)

            if noisy_info.samplerate != target_samplerate:
                 mismatched_samplerate_records.append({
                    "id": row['id'],
                    "column": "noisy",
                    "found_samplerate": noisy_info.samplerate,
                    "expected_samplerate": target_samplerate
                })

        except Exception as e:
            print(f"\n错误：在处理 ID 为 '{row['id']}' 的记录时发生错误: {e}")
            mismatched_samplerate_records.append({
                "id": row['id'],
                "error": str(e)
            })

    # --- 总结验证结果 ---
    if not mismatched_samplerate_records:
        print(f"通过：所有音频文件的采样率均为 {target_samplerate} Hz。")
        print("\n--- 数据集可靠性验证通过！---\n")
        return True
    else:
        print(f"\n错误：发现 {len(mismatched_samplerate_records)} 条记录的采样率不匹配或处理出错！")
        print("以下是前10条有问题的记录详情：")
        for i, record in enumerate(mismatched_samplerate_records[:10]):
            print(f"  - {record}")
        print("\n--- 数据集可靠性验证失败！---\n")
        return False


if __name__ == '__main__':
    # --- 使用示例 ---
    # 请将 'path/to/your/dataset.parquet' 替换为你的实际文件路径
    # 假设我们有一个名为 'sample_data.parquet' 的文件
    
    # 为了能运行这个示例，我们先创建一个假的 Parquet 文件
    '''
    print("正在创建示例 Parquet 文件...")
    # 正确的数据
    good_wav_header = b'RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80>\x00\x00\x00\x7f\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00' # 16kHz
    # 错误采样率的数据
    bad_wav_header_44k = b'RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00D\xac\x00\x00\x88X\x01\x00\x02\x00\x10\x00data\x00\x00\x00\x00' # 44.1kHz

    sample_data = [
        {'id': 'sample_001', 'clean': {'bytes': good_wav_header}, 'noisy': {'bytes': good_wav_header}},
        {'id': 'sample_002', 'clean': {'bytes': good_wav_header}, 'noisy': {'bytes': good_wav_header}},
        # 引入一个采样率错误的样本
        {'id': 'sample_003_bad_sr', 'clean': {'bytes': good_wav_header}, 'noisy': {'bytes': bad_wav_header_44k}},
        # 引入一个缺失值 (None)
        {'id': 'sample_004_missing', 'clean': {'bytes': good_wav_header}, 'noisy': {'bytes': good_wav_header}},
    ]
    sample_df = pd.DataFrame(sample_data)
    sample_df.to_parquet('sample_data.parquet')
    print("示例文件 'sample_data.parquet' 创建完毕。")
    '''

    file_list = [
        '/root/autodl-tmp/data/audio/VoiceBank-DEMAND-16k/data/test-00000-of-00001.parquet',
        '/root/autodl-tmp/data/audio/VoiceBank-DEMAND-16k/data/train-00000-of-00005.parquet',
        '/root/autodl-tmp/data/audio/VoiceBank-DEMAND-16k/data/train-00001-of-00005.parquet',
        '/root/autodl-tmp/data/audio/VoiceBank-DEMAND-16k/data/train-00002-of-00005.parquet',
        '/root/autodl-tmp/data/audio/VoiceBank-DEMAND-16k/data/train-00003-of-00005.parquet',
        '/root/autodl-tmp/data/audio/VoiceBank-DEMAND-16k/data/train-00004-of-00005.parquet',
    ]

    # 对我们创建的示例文件运行验证
    for f in file_list:
        is_valid = validate_audio_dataset(f)
        print('\n\n============================')
        if is_valid:
            print(f"file:{f} 结论：数据集干净、可靠，可以用于后续处理。")
        else:
            print(f"file:{f} 结论：数据集存在问题，请在训练前进行清洗。")
        print('============================\n\n')