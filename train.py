import torch
import soundfile as sf
import io  # 我们需要这个库来处理内存中的 bytes
from torch.utils.data import DataLoader
from datasets import load_dataset, Features, Value
import os
from loss import HybridLoss
from gtcrn import GTCRN
from torch.quantization import get_default_qat_qconfig, prepare_qat
import copy
import torch.optim as optim
from tqdm import tqdm
import re

cache_dir = "/root/autodl-tmp/huggingface_cache"
os.makedirs(cache_dir, exist_ok=True)

# 设置环境变量
os.environ['HF_HOME'] = cache_dir
os.environ['HF_DATASETS_CACHE'] = os.path.join(cache_dir, 'datasets')
os.environ['TRANSFORMERS_CACHE'] = os.path.join(cache_dir, 'transformers')
os.environ['HF_HUB_CACHE'] = os.path.join(cache_dir, 'hub')

def get_dataloader(data_files : dict[str, list[str]]) -> tuple[DataLoader, DataLoader]:
    # 加载 Parquet 文件
    features = Features({
        'id': Value('string'),
        'clean': {
            'bytes': Value('binary'),
            'path': Value('string')
        },
        'noisy': {
            'bytes': Value('binary'),
            'path': Value('string')
        }
    })

    print("正在加载 Parquet 文件...")
    dataset = load_dataset("parquet", data_files=data_files, features=features, keep_in_memory=False)
    print("Parquet 文件加载完毕！")
    print(dataset)

    # 从 bytes 解码音频
    def decode_audio_from_bytes(batch):
        """
        这个新函数接收包含音频 bytes 的批次，
        并直接从内存中解码它们。
        """
        clean_audio_data = []
        noisy_audio_data = []

        # 遍历批次中的每一对 clean/noisy bytes
        for clean_item, noisy_item in zip(batch['clean'], batch['noisy']):
            
            # 2. 从每个字典中提取 'bytes' 键对应的值。
            clean_bytes = clean_item['bytes']
            noisy_bytes = noisy_item['bytes']
            # 使用 io.BytesIO 将 bytes 对象包装成一个“内存中的文件”
            clean_file_like_object = io.BytesIO(clean_bytes)
            noisy_file_like_object = io.BytesIO(noisy_bytes)
            
            # soundfile 可以直接从这个内存文件对象中读取数据
            clean_wav, sr_clean = sf.read(clean_file_like_object)
            noisy_wav, sr_noisy = sf.read(noisy_file_like_object)
            
            # 转换为 PyTorch Tensor
            clean_audio_data.append(torch.tensor(clean_wav, dtype=torch.float32))
            noisy_audio_data.append(torch.tensor(noisy_wav, dtype=torch.float32))

        # 添加新的列
        batch['input_features'] = noisy_audio_data
        batch['labels'] = clean_audio_data
        
        return batch

    # 4. 使用 .map() 将解码函数应用到数据集 (核心步骤)
    print("正在使用 .map() 解码音频...")
    processed_dataset = dataset.map(
        decode_audio_from_bytes, 
        num_proc=4, # 使用多核CPU并行解码
        batched=True,
        remove_columns=['id', 'clean', 'noisy'] # 解码后移除原始的 bytes 列
    )
    print("所有音频已准备好（懒加载模式）！")
    print(processed_dataset)

    # 5. 创建 PyTorch DataLoader (这一步不变)
    # 动态填充的 collate_fn 依然是必要的
    def collate_fn_pad(batch):
        noisy_tensors = [item['input_features'] for item in batch]
        clean_tensors = [item['labels'] for item in batch]
        padded_noisy = torch.nn.utils.rnn.pad_sequence(noisy_tensors, batch_first=True, padding_value=0.0)
        padded_clean = torch.nn.utils.rnn.pad_sequence(clean_tensors, batch_first=True, padding_value=0.0)
        return {'input_features': padded_noisy, 'labels': padded_clean}

    # # 注意：这里我们不需要 set_format，因为 map 函数已经转成了 tensor
    # # 但为了保险起见，可以加上
    processed_dataset.set_format(type='torch', columns=['input_features', 'labels'])

    train_dataset = processed_dataset["train"]
    train_dataloader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=4, collate_fn=collate_fn_pad)

    test_dataset = processed_dataset["test"]
    test_dataloader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=4, collate_fn=collate_fn_pad)

    return train_dataloader, test_dataloader

def convert_state_dict(origin_state_dict):
    state_dict = {}

    target_module = 'att_gru'
    replacement_module = 'att_gru.gru_module'

    # 构建正则表达式模式
    # r'' 表示这是一个原始字符串 (raw string)，避免反斜杠问题
    # \b 是单词边界，确保我们只匹配完整的'att_gru'
    pattern = r'\b' + re.escape(target_module) + r'\b'

    for key, value in origin_state_dict.items():
        if target_module in key:
            # 使用 re.sub() 进行替换
            new_key = re.sub(pattern, replacement_module, key)
            state_dict[new_key] = value
        else:
            state_dict[key] = value

    return state_dict

def load_trained_model(device):
    model_fp32 = GTCRN().to(device)
    ckpt = torch.load(os.path.join('checkpoints', 'model_trained_on_dns3.tar'), map_location=device)
    origin_state_dict = ckpt['model']
    print("Parameters related to att_gru:")
    for key in origin_state_dict.keys():
        if 'att_gru' in key:
            print(key)

    state_dict = convert_state_dict(origin_state_dict)

    # 打印所有包含 "att_gru" 的键
    print("Parameters related to att_gru:")
    for key in state_dict.keys():
        if 'att_gru' in key:
            print(key)

    model_fp32.load_state_dict(state_dict)

    return model_fp32

def evaluate(model, dataloader, device):
    model.eval()
    total_metric = 0
    loss_function = HybridLoss()
    with torch.no_grad():
        for batch in dataloader:
            inputs = batch['input_features']
            targets = batch['labels']
            inputs, targets = inputs.to(device), targets.to(device)
            inputs_spec = torch.stft(inputs, 512, 256, 512, torch.hann_window(512).pow(0.5).to(device), return_complex=False)
            targets_spec = torch.stft(targets, 512, 256, 512, torch.hann_window(512).pow(0.5).to(device), return_complex=False)
            preds_spec = model(inputs_spec)
            metric = loss_function.forward(preds_spec, targets_spec)
            total_metric += metric
    return total_metric / len(dataloader)

def train_for_qat(model, train_loader, val_loader, device):
    model_to_quantize = copy.deepcopy(model)
    model_to_quantize.train()

    qconfig = get_default_qat_qconfig('qnnpack')
    model_to_quantize.qconfig = qconfig

    for m in model_to_quantize.modules():
        if isinstance(m, torch.nn.GRU):
            m.qconfig = None

    model_qat = prepare_qat(model_to_quantize)
    print("Model prepared for QAT:")
    # print(model_qat)

    model_qat = model_qat.to(device)
    optimizer = optim.Adam(model_qat.parameters(), lr=1e-6)
    loss_function = HybridLoss()

    num_epochs = 5
    for epoch in range(num_epochs):
        model_qat.train()
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        
        for batch in progress_bar:
            inputs = batch['input_features']
            targets = batch['labels']
            inputs, targets = inputs.to(device), targets.to(device)

            inputs_spec = torch.stft(inputs, 512, 256, 512, torch.hann_window(512).pow(0.5).to(device), return_complex=False)
            targets_spec = torch.stft(targets, 512, 256, 512, torch.hann_window(512).pow(0.5).to(device), return_complex=False)

            optimizer.zero_grad()
            outputs = model_qat(inputs_spec)
            loss = loss_function.forward(outputs, targets_spec)
            loss.backward()
            optimizer.step()

        # 每个 epoch 结束后在验证集上评估
        qat_metric = evaluate(model_qat, val_loader, device)
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {loss.item():.4f}, Val Metric: {qat_metric:.4f}")

    return model_qat


if __name__ == '__main__':
    data_files = {
        "train": ["/root/autodl-tmp/data/audio/VoiceBank-DEMAND-16k/data/train-00000-of-00005.parquet", 
                "/root/autodl-tmp/data/audio/VoiceBank-DEMAND-16k/data/train-00001-of-00005.parquet",
                "/root/autodl-tmp/data/audio/VoiceBank-DEMAND-16k/data/train-00002-of-00005.parquet",
                "/root/autodl-tmp/data/audio/VoiceBank-DEMAND-16k/data/train-00003-of-00005.parquet",
                "/root/autodl-tmp/data/audio/VoiceBank-DEMAND-16k/data/train-00004-of-00005.parquet"],
        "test": ["/root/autodl-tmp/data/audio/VoiceBank-DEMAND-16k/data/test-00000-of-00001.parquet"]
    }
    train_dataloader, test_dataloader = get_dataloader(data_files)

    # load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device is ", device)
    model = load_trained_model(device)

    ## evaluate model
    baseline_loss = evaluate(model, test_dataloader, device)
    print('(fp32)baseline loss is ', baseline_loss)

    # do quant train
    model_qat = train_for_qat(model, train_dataloader, test_dataloader, device)
    # do quant convert
    model_qat.eval()
    model_qat_cpu = model_qat.to("cpu")
    model_int8 = torch.quantization.convert(model_qat_cpu)

    print(model_int8)

    # save the model ckpt
    checkpoint_path = "gtcrn_quantized_int8_checkpoint.pth"
    print(f"INT8 model state_dict saved to {checkpoint_path}")
    torch.save(model_int8.state_dict(), checkpoint_path)


    int8_metric = evaluate(model_int8, test_dataloader, "cpu")
    print('(int8)loss is ', int8_metric)