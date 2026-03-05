import torch
import torch.nn as nn
from tcn_gtcrn import GTCRN_TCN as GTCRN

def export_onnx_for_snpe():
    # 1. 配置路径
    onnx_path = "gtcrn_streaming.onnx"
    device = "cpu"

    # 2. 加载模型
    model = GTCRN().to(device)
    # 加载你训练好的权重
    ckpt = torch.load("checkpoints/gtcrn_best_pesq.pth", map_location=device)
    if 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # 3. 准备 Dummy Input (静态维度)
    # 输入音频帧: [Batch=1, F=257, T=1, Complex=2] (或者根据你代码里的输入处理逻辑)
    # 注意：如果你的模型 forward 接收的是 STFT 后的频谱：
    dummy_input = torch.randn(1, 257, 1, 2).to(device)

    # 4. 准备 Dummy Caches (对应 8 个层)
    # 基础通道 C=24，内部翻倍为 48，频率维度 33
    channels = 24 * 2
    freq_dim = 33
    dilations = [1, 2, 4, 8, 1, 2, 4, 8]
    
    dummy_caches = []
    input_names = ['input_spec']
    output_names = ['output_spec']
    
    # 构造 Cache 的输入输出名字
    for i, d in enumerate(dilations):
        # Cache Shape: [1, 48, 2*d, 33]
        cache = torch.randn(1, channels, 2*d, freq_dim).to(device)
        dummy_caches.append(cache)
        
        input_names.append(f"cache_in_{i}")
        output_names.append(f"cache_out_{i}")

    # 5. 包装模型以解包 List (ONNX 导出时不支持列表输入，最好展开)
    class ONNXWrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
            
        def forward(self, x, c0, c1, c2, c3, c4, c5, c6, c7):
            # 将散装参数重新打包成 list 传给模型
            caches = [c0, c1, c2, c3, c4, c5, c6, c7]
            out, next_caches = self.model(x, caches)
            # 将结果解包返回
            return out, next_caches[0], next_caches[1], next_caches[2], next_caches[3], \
                   next_caches[4], next_caches[5], next_caches[6], next_caches[7]

    wrapper = ONNXWrapper(model)

    # 6. 导出 ONNX
    # 组合所有输入参数
    model_inputs = (dummy_input, *dummy_caches)
    
    torch.onnx.export(
        wrapper,
        model_inputs,
        onnx_path,
        export_params=True,
        opset_version=13,          # SNPE/QNN 对 opset 11 支持最好
        do_constant_folding=True,
        input_names=input_names,   # ['input_spec', 'cache_in_0', ..., 'cache_in_7']
        output_names=output_names, # ['output_spec', 'cache_out_0', ..., 'cache_out_7']
        # ⚠️ 关键：HTP 推理强烈建议使用静态 Shape，不要开启 dynamic_axes
        # dynamic_axes=None 
    )
    
    print(f"✅ ONNX 导出成功: {onnx_path}")
    print("Inputs:", input_names)
    print("Outputs:", output_names)

if __name__ == "__main__":
    export_onnx_for_snpe()