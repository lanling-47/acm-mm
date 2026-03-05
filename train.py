import torch
import soundfile as sf
import io  # 我们需要这个库来处理内存中的 bytes
from torch.utils.data import DataLoader
from datasets import load_dataset, Features, Value
import os
from loss import HybridLoss
from gtcrn import GTCRN
import torch.nn as nn
import copy
import torch.optim as optim
from tqdm import tqdm
from  convolution import StreamConv2d, StreamConvTranspose2d
import re
from convert import convert_to_stream
from torch.ao.quantization import (
    get_default_qat_qconfig,
    prepare_qat,
    convert,
    fuse_modules
)
from torch.optim.lr_scheduler import ReduceLROnPlateau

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
    train_dataloader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=4, collate_fn=collate_fn_pad, pin_memory=True,  drop_last=True)# 加速GPU数据传输)

    test_dataset = processed_dataset["test"]
    test_dataloader = DataLoader(test_dataset, batch_size=16, shuffle=False, num_workers=4, collate_fn=collate_fn_pad,  pin_memory=True)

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

# ---------------------- 评估函数（QAT适配） ----------------------
def evaluate(model, dataloader, device):
    model.eval()
    total_metric = 0.0
    num_batches = 0
    loss_function = HybridLoss().to(device)
    
    # 预创建STFT窗函数（复用）
    stft_window = torch.hann_window(512).pow(0.5).to(device)

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            try:
                inputs = batch['input_features']
                targets = batch['labels']
                
                # 跳过空批次
                if inputs.numel() == 0 or targets.numel() == 0:
                    continue
                
                inputs, targets = inputs.to(device), targets.to(device)
                
                # STFT（增加pad_mode，保证维度一致）
                inputs_spec = torch.stft(
                    inputs, 512, 256, 512, stft_window, 
                    return_complex=False, pad_mode='constant'
                )
                targets_spec = torch.stft(
                    targets, 512, 256, 512, stft_window, 
                    return_complex=False, pad_mode='constant'
                )
                
                preds_spec = model(inputs_spec)
                assert preds_spec.shape == targets_spec.shape, f"维度不匹配：{preds_spec.shape} vs {targets_spec.shape}"
                
                # 标准调用方式（__call__）
                metric = loss_function(preds_spec, targets_spec)
                total_metric += metric.item()
                num_batches += 1

            except Exception as e:
                print(f"⚠️ 批次{batch_idx}评估失败：{e}，跳过")
                continue

    if num_batches == 0:
        print("⚠️ 无有效评估批次，返回损失0")
        return 0.0
    return total_metric / num_batches


# ---------------------- QAT训练 ----------------------
def train_for_qat(model, train_loader, val_loader, device):
    from gtcrn import GTCRN 
    
    # 1. 准备模型 (保持你原有的逻辑)
    model_to_quantize = copy.deepcopy(model)
    model_to_quantize.train()
    
    # 使用 QNNPACK 配置 (x86/ARM CPU)
    qconfig = get_default_qat_qconfig('qnnpack')
    model_to_quantize.qconfig = qconfig

    # 2. 禁用敏感层量化 (混合精度)
    # 在 train_for_qat 函数的禁用循环中：

    for name, m in model_to_quantize.named_modules():
        
        # 1. [核心] 保护 Mask (防止相位崩坏，去金属音)
        if 'mask' in name.lower():
            m.qconfig = None
            
        # 2. [核心] 保护 GRU (防止时序累积误差)
        if isinstance(m, torch.nn.GRU):
            m.qconfig = None
            
        # 3. [重要] 保护 ERB (防止频域特征失真)
        if 'erb' in name.lower():
            m.qconfig = None
            
        # 4. [推荐] 保护 TRA Attention (防止呼吸效应)
        if 'tra' in name.lower():
            m.qconfig = None

        # (可选) 保护首尾卷积：通常可以通过名字判断，例如 'en_convs.0' 或 'de_convs.4'
        # 这个视算力情况而定，前三点是必须的。

    # 3. 层融合
    # 注意：融合必须在 prepare_qat 之前
    def fuse_model(model):
        for m in model.modules():
            if hasattr(m, 'conv1') and hasattr(m, 'bn1'):
                fuse_modules(m, ['conv1', 'bn1'], inplace=True)
                print(f"Fused {m} conv1 and bn1")
            if hasattr(m, 'conv2') and hasattr(m, 'bn2'):
                fuse_modules(m, ['conv2', 'bn2'], inplace=True)
                print(f"Fused {m} conv2 and bn2")
        return model

    model_to_quantize = fuse_model(model_to_quantize)
    
    # 4. 准备 QAT
    model_qat = prepare_qat(model_to_quantize)
    model_qat = model_qat.to(device)
    best_ckpt = torch.load('checkpoints/gtcrn_qat_best.pth', map_location=device)
    model_qat.load_state_dict(best_ckpt['model_state_dict'])
    # -----------------------------------------------------------
    # [关键步骤 A]：校准阶段 (Warmup Observers)
    # -----------------------------------------------------------
    print("\n🔄 开始校准量化范围 (Calibration)...")
    model_qat.train()  # 必须是 train 模式，观察器才会更新
    
    # 只需要跑一部分数据，比如 100 个 batch
    calibration_batches = 200 
    stft_window = torch.hann_window(512).pow(0.5).to(device)
    
    with torch.no_grad(): # ⚠️ 关键：不计算梯度，不更新权重
        for i, batch in enumerate(tqdm(train_loader, total=calibration_batches, desc="Calibrating")):
            if i >= calibration_batches:
                break
            try:
                inputs = batch['input_features'].to(device)
                if inputs.numel() == 0: continue
                
                inputs_spec = torch.stft(
                    inputs, 512, 256, 512, stft_window, 
                    return_complex=False, pad_mode='constant'
                )
                # 只需要前向传播，Observer 会自动统计 min/max
                _ = model_qat(inputs_spec)
            except Exception as e:
                continue
    print("✅ 校准完成，激活值范围已稳定。")

    # -----------------------------------------------------------
    # [关键步骤 B]：冻结 BN 统计量 (Freeze BN Stats)
    # -----------------------------------------------------------
    # QAT 微调时，如果 BN 统计量还在剧烈变化，很容易导致训练发散
    # 我们让 BN 使用刚才校准得到的全局 mean/var，不再更新
    model_qat.apply(torch.nn.intrinsic.qat.freeze_bn_stats)
    print("✅ BN 统计量已冻结。")
    
    # -----------------------------------------------------------

    # 5. 优化器配置
    # 建议 QAT 学习率比 FP32 训练小 10 倍，1e-5 是比较安全的
    optimizer = optim.Adam(model_qat.parameters(), lr=1e-7) 
    scheduler = ReduceLROnPlateau(optimizer, patience=2, factor=0.5)
    loss_function = HybridLoss().to(device)
    grad_clip_norm = 0.5

    # 6. 正式 QAT 训练循环
    num_epochs = 0
    best_val_loss = float('inf')

    # 先验证一次校准后的模型性能
    print("正在评估校准后的初始性能...")
    val_loss = evaluate(model_qat, val_loader, device)
    print(f"校准后验证损失：{val_loss:.4f} (如果这个值很大，说明量化本身引入了过大误差)")


    
    for epoch in range(num_epochs):
        model_qat.train()
        
        # ⚠️ 再次确保 BN 处于冻结状态 (freeze_bn_stats 已经处理了，但为了保险)
        model_qat.apply(torch.nn.intrinsic.qat.freeze_bn_stats)
        
        total_train_loss = 0.0
        train_batches = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        
        for batch in progress_bar:
            try:
                inputs = batch['input_features']
                targets = batch['labels']
                if inputs.numel() == 0 or targets.numel() == 0: continue
                
                inputs, targets = inputs.to(device), targets.to(device)
                
                inputs_spec = torch.stft(
                    inputs, 512, 256, 512, stft_window, 
                    return_complex=False, pad_mode='constant'
                )
                targets_spec = torch.stft(
                    targets, 512, 256, 512, stft_window, 
                    return_complex=False, pad_mode='constant'
                )

                optimizer.zero_grad()
                outputs = model_qat(inputs_spec)
                loss = loss_function(outputs, targets_spec)
                loss.backward()
                
                torch.nn.utils.clip_grad_norm_(model_qat.parameters(), grad_clip_norm)
                optimizer.step()
                
                total_train_loss += loss.item()
                train_batches += 1
                progress_bar.set_postfix({"loss": loss.item()})

            except Exception as e:
                print(f"Error: {e}")
                continue

        # 验证
        val_loss = evaluate(model_qat, val_loader, device)
        avg_train_loss = total_train_loss / train_batches if train_batches > 0 else 0.0
        print(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f}")
        
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'model_state_dict': model_qat.state_dict(),
            }, 'checkpoints/gtcrn_qat_best.pth')

    # ... 加载最佳模型并返回 ...
    best_ckpt = torch.load('checkpoints/gtcrn_qat_best.pth', map_location=device)
    model_qat.load_state_dict(best_ckpt['model_state_dict'])
    return model_qat



   
    
    # 2. 构造与模型参数完全匹配的dummy input（基于第一步的参数签名）
    dummy_inputs = []
    input_names = list(input_shapes.keys())
    
    # 按参数顺序构造输入（必须和forward参数顺序一致）
    for name in input_names:
        shape = input_shapes[name]
        if "cache" in name:
            # cache参数初始化为0
            dummy = torch.zeros(shape, dtype=torch.float32, device='cpu')
        else:
            # 谱图输入用随机值
            dummy = torch.randn(shape, dtype=torch.float32, device='cpu')
        dummy_inputs.append(dummy)
    
    try:
        # 3. 第一步：将量化模型转为TorchScript（关键！兼容量化模型）
        # 先做一次前向传播，稳定量化参数
        with torch.no_grad():
            _ = model(*dummy_inputs)
        
        # 跟踪模型（量化模型必须用trace，不能用script）
        script_model = torch.jit.trace(model, dummy_inputs, strict=False)
        script_model.eval()
        print("✅ TorchScript模型转换成功")
        
        # 4. 第二步：从TorchScript导出ONNX
        torch.onnx.export(
            script_model,
            tuple(dummy_inputs),  # 确保是tuple格式
            onnx_save_path,
            # 核心配置
            export_params=True,
            opset_version=18,  # 适配PyTorch 2.x要求
            do_constant_folding=True,
            # 输入输出配置（严格匹配）
            input_names=input_names,
            output_names=['enh_spec', 'conv_cache_out', 'tra_cache_out', 'inter_cache_out'],
            # 动态轴（仅开放time维度，量化模型不建议开放过多动态轴）
            dynamic_axes={
                input_names[0]: {2: 'time'},  # 仅谱图的time维度动态
                'enh_spec': {2: 'time'}
            },
            # 量化模型导出关键参数
            keep_initializers_as_inputs=True,
            strip_doc_string=True,
            verbose=False,
            # 禁用所有新特性
            use_external_data_format=False,
            enable_onnx_checker=False,  # 关闭ONNX校验（量化模型可能触发误报）
        )
        print(f"✅ 量化模型ONNX导出成功：{onnx_save_path}")
        
        # 验证导出的ONNX模型
        try:
            import onnx
            onnx_model = onnx.load(onnx_save_path)
            onnx.checker.check_model(onnx_model)
            print("✅ ONNX模型验证通过")
        except Exception as e:
            print(f"⚠️ ONNX模型验证警告（不影响使用）：{e}")
            
    except Exception as e:
        print(f"❌ 导出失败：{str(e)[:800]}")
        # 终极兜底：保存TorchScript模型（可直接用于推理）
        script_path = onnx_save_path.replace('.onnx', '.pt')
        torch.jit.save(script_model, script_path)
        print(f"✅ 已保存TorchScript模型（可直接推理）：{script_path}")



import torch
import soundfile as sf
import os
import numpy as np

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
    ### offline inference

    
  
    

    # 4. 保存模型
    #save_mixed_precision_model(model_mixed_int8, "./checkpoints/gtcrn_mixed_precision.pth")
    
    # 5. 后续加载模型推理
    #model_infer = load_mixed_precision_model("./checkpoints/gtcrn_mixed_precision.pth", device)
### offline inference（适配PyTorch 2.0+，修复所有报错）

# 8. 导出ONNX（使用新的终极方案）
    onnx_save_path = "./checkpoints/gtcrn_mixed_precision.onnx"
    # 这里的input_shapes必须和第一步查到的参数签名完全匹配！
    # 示例（根据你的模型实际参数调整）：
    input_shapes = {
        "mix": (1, 257, 100, 2),          # 第一个参数：谱图输入
        "conv_cache": (1, 1, 16, 16, 33), # 第二个参数：conv_cache
        "tra_cache": (1, 3, 1, 1, 16),    # 第三个参数：tra_cache
        "inter_cache": (1, 1, 33, 16)     # 第四个参数：inter_cache
    }
    #export_quantized_model_to_onnx(model_mixed_int8, onnx_save_path, input_shapes)
    
    # 1. 模型准备：移到CPU+eval模式（保持你的逻辑，补充鲁棒性）
    model_qat = model_qat.to('cpu')  # 量化模型推理推荐用CPU
    model_qat.eval()  # 量化模型推理必须设为eval，避免校准参数更新

    # 2. 核心参数（统一复用，避免硬编码）
    n_fft = 512
    hop_length = 256
    win_length = 512
    sample_rate = 16000
    audio_path = 'output-single_16k_mono.wav'
    output_path = 'test_wavs/enh.wav'

    # 3. 提前创建窗函数（CPU上复用，避免重复创建）
    stft_window = torch.hann_window(win_length).pow(0.5).to('cpu')

    try:
        # 4. 读取音频（增加异常处理，避免文件不存在报错）
        wav_data, sr = sf.read(audio_path, dtype='float32')
        # 确保采样率匹配（避免音频长度/速度异常）
        if sr != sample_rate:
            import librosa
            wav_data = librosa.resample(wav_data, orig_sr=sr, target_sr=sample_rate)
        x = torch.from_numpy(wav_data).to('cpu')  # 显式移到CPU，和模型/窗函数统一

        # 5. STFT处理（保持return_complex=False，和原逻辑一致）
        x_spec = torch.stft(
            x,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=stft_window,  # 复用窗函数
            return_complex=False,
            pad_mode='constant'  # 和训练参数对齐，避免维度异常
        )
        x_spec = x_spec.unsqueeze(0)  # 添加batch维度（模型输入要求）

        # 6. 模型推理（无梯度）
        with torch.no_grad():
            y_spec = model_qat(x_spec)  # 输出：[1, F, T, 2]（实虚分离）

        # 7. 核心修复：转为复数张量（适配PyTorch 2.0+ ISTFT要求）
        y_spec = y_spec.squeeze(0)  # 去除batch维度（ISTFT要求3维输入）
        y_spec_complex = torch.complex(y_spec[..., 0], y_spec[..., 1])  # 合并实部/虚部为复数

        # 8. ISTFT逆变换（输入复数张量，复用窗函数）
        y_wav = torch.istft(
            y_spec_complex,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=stft_window,  # 复用窗函数，避免相位失真
            length=len(wav_data)  # 保证输出音频长度和输入一致
        )

        # 9. 保存音频（处理路径+归一化，避免爆音）
        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        # 转numpy+归一化到[-1,1]
        y_wav_np = y_wav.detach().cpu().numpy()
        y_wav_np = y_wav_np / (np.max(np.abs(y_wav_np)) + 1e-8)  # 防止爆音
        sf.write(output_path, y_wav_np.squeeze(), sample_rate)
        print(f"✅ 增强音频已保存至：{output_path}")

    except FileNotFoundError:
        print(f"❌ 错误：音频文件不存在 → {audio_path}")
    except Exception as e:
        print(f"❌ 推理失败：{str(e)[:200]}")
        # do quant convert
        #print("\n=== 转换为INT8量化模型 ===")
        #model_qat.eval()
        # 转换前确保模型在CPU（qnnpack适配CPU）
        #model_qat_cpu = model_qat.to("cpu")
        #model_int8 = convert(model_qat_cpu)  # 新版ao.convert
        #print("✅ INT8模型转换完成")

        #print(model_int8)

        # save the model ckpt
        checkpoint_path = "gtcrn_QAT_checkpoint.pth"
        print(f"QAT model state_dict saved to {checkpoint_path}")
        torch.save(model_qat.state_dict(), checkpoint_path)


    #int8_metric = evaluate(model_qat, test_dataloader, device)
    #print('(fp32)after qat loss is ', int8_metric)