import sys
import os
import pandas as pd

# 1. 将微软官方的 DNSMOS 目录加入环境变量 (请确保路径与你克隆的路径一致)
dns_challenge_dir = '/root/autodl-tmp/DNS-Challenge/DNSMOS'
sys.path.append(dns_challenge_dir)

try:
    from dnsmos_local import ComputeScore
except ImportError:
    print(f"❌ 找不到官方脚本！请检查 {dns_challenge_dir} 目录下是否有 dnsmos_local.py")
    sys.exit(1)

def run_dnsmos_evaluation():
    # 2. 初始化微软官方的打分器 (加载两个核心的 ONNX 模型)
    primary_model_path = os.path.join(dns_challenge_dir, 'sig_bak_ovr.onnx')
    p808_model_path = os.path.join(dns_challenge_dir, 'model_v8.onnx')
    
    if not os.path.exists(primary_model_path):
        print("❌ 找不到 ONNX 权重文件！请确保你完整克隆了 DNS-Challenge 仓库。")
        return

    print("🚀 正在加载 DNSMOS 深度打分模型...")
    compute_score = ComputeScore(primary_model_path, p808_model_path)
    
    # 3. 指定你要打分的音频文件
    wav_files = [
        'test_wavs/mix.wav',          # 原始带噪音频
        'test_wavs/enh_offline.wav',  # 离线推断增强音频
        'test_wavs/enh_stream.wav'    # 流式推断增强音频
    ]
    
    results = []
    print("🎧 开始听音打分...\n")
    
    for wav in wav_files:
        if os.path.exists(wav):
            # 核心打分逻辑
            score_dict = compute_score(wav)
            results.append({
                '音频文件': os.path.basename(wav),
                'SIG (人声保真) ↑': round(score_dict['SIG'], 3),
                'BAK (背景去噪) ↑': round(score_dict['BAK'], 3),
                'OVRL (综合听感) ↑': round(score_dict['OVRL'], 3),
                'P808 (传统MOS) ↑': round(score_dict['P808_MOS'], 3)
            })
        else:
            print(f"⚠️ 找不到文件: {wav}")
            
    # 4. 打印漂亮的 Markdown 表格
    if results:
        df = pd.DataFrame(results)
        print("📊 DNSMOS 测评最终成绩单 (满分 5.0)：")
        print("-" * 60)
        print(df.to_markdown(index=False))
        print("-" * 60)
        print("💡 指标解读:")
        print(" - SIG > 3.2: 人声还原度优秀，基本没有机械音和吞字。")
        print(" - BAK > 4.0: 背景噪音压制得极其干净。")
        print(" - OVRL > 3.0: 达到了商用端侧降噪算法的标准。")

if __name__ == "__main__":
    run_dnsmos_evaluation()