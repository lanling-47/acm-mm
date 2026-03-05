import torch
import os
import torch.onnx
from tcn_gtcrn import GTCRN_TCN

def export_streaming_onnx(ckpt_path, onnx_path):
    device = torch.device('cpu')
    model = GTCRN_TCN().to(device)
    
    if os.path.exists(ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location=device)
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        model.load_state_dict(state_dict)
        print(f"✅ 已加载权重: {ckpt_path}")
    
    model.eval()

    # 1. 严格定义静态维度
    batch = 1
    freq_bins = 256
    time_steps = 1
    channels = 16
    cache_len = 2
    feature_f = 32

    # 2. 构造虚拟输入
    dummy_mix = torch.randn(batch, freq_bins, time_steps, 2)
    dummy_c1 = torch.zeros(batch, channels, cache_len, feature_f)
    dummy_c2 = torch.zeros(batch, channels, cache_len, feature_f)

    input_names = ["mix", "cache1", "cache2"]
    output_names = ["enh", "next_cache1", "next_cache2"]

    print(f"🚀 正在导出 ONNX 至: {onnx_path} ...")
    
    # --- 核心修复：禁用 PyTorch 2.x 的新版 Exporter 逻辑 ---
    # 我们使用这种传统的调用方式，并添加一些关键参数
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_mix, dummy_c1, dummy_c2),
            onnx_path,
            export_params=True,
            opset_version=11,      # 高通工具链适配度最高的版本
            do_constant_folding=True,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=None,      # 强制锁定维度
            # 关键：以下参数能防止触发导致报错的新版优化器
            operator_export_type=torch.onnx.OperatorExportTypes.ONNX
        )
    print("✨ ONNX 导出成功！")

if __name__ == "__main__":
    os.makedirs('stream', exist_ok=True)
    export_streaming_onnx('checkpoints/gtcrn_best.pth', 'stream/gtcrn_tcn_stream.onnx')