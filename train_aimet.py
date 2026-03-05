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
import itertools
import torchvision
# Add these imports after existing imports
from aimet_torch import QuantizationSimModel
from aimet_torch.common.defs import QuantScheme
from aimet_torch.batch_norm_fold import fold_all_batch_norms
from torch.optim.lr_scheduler import ReduceLROnPlateau

from aimet_torch.cross_layer_equalization import equalize_model
from aimet_torch.bias_correction import correct_bias
from aimet_torch.quantsim import QuantizationSimModel
from aimet_torch.common.defs import QuantScheme
from aimet_torch.batch_norm_fold import fold_all_batch_norms

cache_dir = "/root/autodl-tmp/huggingface_cache"
os.makedirs(cache_dir, exist_ok=True)
CONFIG_FILE_PATH = 'aimet_config_gru.json'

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
    #print(dataset)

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
   # print("Parameters related to att_gru:")
   # for key in origin_state_dict.keys():
       # if 'att_gru' in key:
            #print(key)

    state_dict = convert_state_dict(origin_state_dict)

    # 打印所有包含 "att_gru" 的键
    #print("Parameters related to att_gru:")
    '''
    for key in state_dict.keys():
        if 'att_gru' in key:
            print(key)
'''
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

# Add these imports after existing imports
from aimet_torch import QuantizationSimModel
from aimet_torch.common.defs import QuantScheme
from aimet_torch.batch_norm_fold import fold_all_batch_norms

def train_for_qat_aimet(model, train_loader, val_loader, device):
    # 1. 准备模型
    model_to_quantize = copy.deepcopy(model).to(device)
    model_to_quantize.eval() # 预处理阶段保持 eval
    
    # 修正：增大 Dummy Input 时间维度，防止 Conv 层缩减到 0
    dummy_input = torch.randn(1, 257, 64, 2, device=device)

    print("Step 1: Batch Norm Folding...")
    _ = fold_all_batch_norms(model_to_quantize, input_shapes=(1, 257, 64, 2))

    # --- 关键改进 Step 2: Cross Layer Equalization (CLE) ---
    # 官方建议：这是提升 Depthwise Conv 量化精度的神器
    print("Step 2: Cross Layer Equalization (CLE)...")
    try:
        # equalize_model 会自动平衡权重分布
        equalize_model(model_to_quantize, input_shapes=(1, 257, 64, 2))
    except Exception as e:
        print(f"Warning: CLE failed (possibly due to GRU/Complex layers). Skipping. Error: {e}")
        # 如果 CLE 报错，通常是因为模型里有不支持的层结构，可以跳过，但效果会打折

    # --- 关键改进 Step 3: Bias Correction (可选，但推荐) ---
    # 使用少量数据校正偏差，消除量化引入的 DC Shift
    # params = {
    #     "num_quant_samples": 16,
    #     "num_bias_correct_samples": 16,
    #     "data_loader": train_loader
    # }
    # correct_bias(model_to_quantize, params, ...) 
    # (由于 GTCRN 结构复杂，bias correction 可能会比较慢，此处暂时注释，若精度不够再开)

    # 3. 创建 QuantizationSimModel
    # 必须使用 training_range_learning，让网络自己学习最佳的截断值
    print("Step 3: Creating Quantization Simulation Model...")
    sim = QuantizationSimModel(model_to_quantize, dummy_input, 
                               default_param_bw=8, 
                               default_output_bw=8, 
                               config_file="aimet_config_gru.json", # 强烈建议沿用我之前给出的混合精度配置
                               quant_scheme=QuantScheme.training_range_learning_with_tf_init)
    
    sim.model = sim.model.to(device)

    # 4. Compute Encodings (初始校准)
    print("Step 4: Computing Initial Encodings...")
    
    @torch.no_grad()
    # --- 修改处：添加 args 参数 ---
    def pass_calibration_data(model: torch.nn.Module, args): 
    # ---------------------------
        model.eval()
        # 使用 200-300 个 batch 以获取稳定的统计值
        # 注意：这里我们不需要使用 args，因为数据加载器在外部已经定义好了
        for batch in itertools.islice(train_loader, 200):
            inputs = batch['input_features'].to(device)
            inputs_spec = torch.stft(inputs, 512, 256, 512, 
                                     torch.hann_window(512).pow(0.5).to(device), 
                                     return_complex=False)
            _ = model(inputs_spec)

    # 调用保持不变，args=None 会被传给上面的 args 参数
    sim.compute_encodings(pass_calibration_data, forward_pass_callback_args=None)

    # --- 关键改进 Step 5: QAT 训练设置 ---
    
    # 技巧 A: 冻结 Batch Norm 的统计数据
    # 在 QAT 中，我们希望学习权重和量化参数，不希望 BN 的 running_mean/var 乱跑
    # 因为 sim.model 里的 BN 已经被折叠了，残留的 BN 应该设为 eval 模式
    def freeze_bn(m):
        if isinstance(m, torch.nn.BatchNorm2d) or isinstance(m, torch.nn.BatchNorm1d):
            m.eval()
    sim.model.apply(freeze_bn)

    # 技巧 B: 学习率策略
    # QAT 是微调，LR 必须小。通常是原始训练 LR 的 1/10 或 1/100
    optimizer = torch.optim.Adam(sim.model.parameters(), lr=1e-5)
    
    # 技巧 C: 专门为 Quantizers 设置参数组 (高级)
    # 我们可以给“量化参数(scale/offset)”和“模型权重”设置不同的学习率
    # 但为简单起见，先统一用 1e-5
    
    scheduler = ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    loss_fn = HybridLoss()

    num_epochs = 6 # QAT 需要一定轮数来收敛
    best_metric = float('inf')

    print("Step 5: Starting QAT Loop...")
    for epoch in range(num_epochs):
        sim.model.train()
        sim.model.apply(freeze_bn) # 确保每个 epoch 开始都再次冻结 BN
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        total_loss = 0
        
        for batch in progress_bar:
            inputs = batch['input_features'].to(device)
            targets = batch['labels'].to(device)

            inputs_spec = torch.stft(inputs, 512, 256, 512, torch.hann_window(512).pow(0.5).to(device), return_complex=False)
            targets_spec = torch.stft(targets, 512, 256, 512, torch.hann_window(512).pow(0.5).to(device), return_complex=False)

            logits = sim.model(inputs_spec)
            loss = loss_fn(logits, targets_spec)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({"loss": loss.item()})
        
        # Validation
        avg_loss = total_loss / len(train_loader)
        qat_metric = evaluate(sim.model, val_loader, device)
        
        print(f"Epoch {epoch+1}: Train Loss {avg_loss:.4f}, Val Metric {qat_metric:.4f}")
        scheduler.step(qat_metric)

        # 保存逻辑
        if qat_metric < best_metric:
            best_metric = qat_metric
            torch.save(sim.model.state_dict(), "best_qat_model.pth")
            # 同时也导出 encodings，这对后续部署很重要
            sim.export(path="./export", filename_prefix="gtcrn_qat", dummy_input=dummy_input.cpu())

    return sim

# Add a new function for PTQ (post-training quantization without training)
def apply_ptq_aimet(model, train_loader, device):
    model.eval()
    # 修正时间维度
    dummy_input = torch.randn(1, 257, 64, 2, device=device)
    
    # 必须重新做一次 fold，因为传入的 model 是原始的
    try:
        fold_all_batch_norms(model, input_shapes=(1, 257, 64, 2))
        print("BN折叠完成")
    except Exception as e:
        print(f"Warning: BN folding failed. Skipping. Error: {e}")
    
    try:
        # ResNet Demo的equalize_model调用方式，GTCRN跳过GRU层
        equalize_model(model, input_shapes=(1, 257, 64, 2))
        print("CLE完成")
    except Exception as e:
        print(f"CLE失败（GRU层不支持）：{e}")
    
    sim = QuantizationSimModel(model, dummy_input, 
                               default_param_bw=8, # 如果目标是全 INT8，这里建议先设为 8 试试
                               default_output_bw=8, 
                               config_file=CONFIG_FILE_PATH, # 使用相同的 Config
                               quant_scheme=QuantScheme.post_training_tf_enhanced,
                               in_place=False)

    # ... (其余部分保持不变)
    
    
    # Define calibration function using training data
    @torch.no_grad()
    def pass_calibration_data(model: torch.nn.Module):
        for batch in itertools.islice(train_loader, 100):  # Use 10 batches for calibration
            inputs = batch['input_features'].to(device)
            inputs_spec = torch.stft(inputs, 512, 256, 512, torch.hann_window(512).pow(0.5).to(device), return_complex=False)
            _ = model(inputs_spec)
    # 在 sim = QuantizationSimModel(...) 之后，compute_encodings 之前添加：
    for name, module in sim.model.named_modules():
        # 找到你的 mask 模块，名字取决于模型结构，通常是 'mask'
        if 'mask'  in name: 
            # 移除该模块的所有量化器
            if hasattr(module, 'output_quantizers'):
                module.output_quantizers = torch.nn.ModuleList([None])
            if hasattr(module, 'input_quantizers'):
                module.input_quantizers = torch.nn.ModuleList([None] * len(module.input_quantizers))
            print(f"Skipping quantization for: {name}")
    # Compute encodings
    sim.compute_encodings(pass_calibration_data)

    return sim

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

    # Step 1: Apply PTQ
    print("Starting PTQ...")
    sim_ptq = apply_ptq_aimet(model, train_dataloader, device)
    ptq_metric = evaluate(sim_ptq.model, test_dataloader, device)
    print(f'(PTQ) loss is {ptq_metric}')

    # Step 2: Apply QAT based on PTQ (use original model, calibrate in QAT)
    print("Starting QAT based on PTQ...")
    sim_qat = train_for_qat_aimet(model, train_dataloader, test_dataloader, device)  # Pass original model
    model_quantized = sim_qat.model
    print("QAT completed.")

    # Evaluate final quantized model
    int8_metric = evaluate(model_quantized, test_dataloader, device)
    print('(final int8) loss is ', int8_metric)

    # Save quantized model state_dict
    checkpoint_path = "gtcrn_quantized_int8_checkpoint.pth"
    print(f"INT8 model state_dict saved to {checkpoint_path}")
    torch.save(model_quantized.state_dict(), checkpoint_path)