import os
import glob
import numpy as np
import soundfile as sf
import onnxruntime as ort
from tqdm import tqdm
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
import traceback
import librosa
from pystoi import stoi

# ================= 配置区域 =================
# 干净语音所在的文件夹 (用于计算 SNR 和 STOI)
CLEAN_DIR = "/root/autodl-tmp/fixed_dns_dataset_20k/val/clean"
# ============================================

def calculate_si_snr(estimated, original):
    """
    计算 Scale-Invariant Signal-to-Noise Ratio (SI-SNR)
    """
    # 确保长度一致
    min_len = min(len(estimated), len(original))
    est = estimated[:min_len]
    orig = original[:min_len]

    # 去均值
    est = est - np.mean(est)
    orig = orig - np.mean(orig)

    # 计算尺度缩放因子 alpha
    alpha = np.sum(est * orig) / (np.sum(orig ** 2) + 1e-8)
    
    # 目标信号投影
    target_scaled = alpha * orig
    
    # 噪声信号
    noise = est - target_scaled
    
    # 计算 SI-SNR
    val = 10 * np.log10(np.sum(target_scaled ** 2) / (np.sum(noise ** 2) + 1e-8) + 1e-8)
    return val

class ComputeScore:
    def __init__(self, primary_model_path, p808_model_path):
        self.onnx_sess = ort.InferenceSession(primary_model_path, providers=['CPUExecutionProvider'])
        self.p808_onnx_sess = ort.InferenceSession(p808_model_path, providers=['CPUExecutionProvider'])
        
        self.primary_input_name = self.onnx_sess.get_inputs()[0].name
        self.p808_input_name = self.p808_onnx_sess.get_inputs()[0].name
        
    def audio_melspec(self, audio, n_mels=120, frame_size=320, hop_length=160, sr=16000, to_db=True):
        mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_fft=frame_size + 1, hop_length=hop_length, n_mels=n_mels)
        if to_db:
            mel_spec = (librosa.power_to_db(mel_spec, ref=np.max) + 40) / 40
        return mel_spec.T

    def get_polyfit_val(self, sig, bak, ovr, is_personalized_MOS=False):
        if is_personalized_MOS:
            p_ovr = np.poly1d([-0.00533021,  0.005101  ,  1.18058766, -0.11236046])
            p_sig = np.poly1d([-0.01019296,  0.02751166,  1.19576786, -0.24348726])
            p_bak = np.poly1d([-0.04976499,  0.44276479, -0.1644611 ,  0.96883132])
        else:
            p_ovr = np.poly1d([-0.06766283,  1.11546468,  0.04602535])
            p_sig = np.poly1d([-0.08397278,  1.22083953,  0.0052439 ])
            p_bak = np.poly1d([-0.13166888,  1.60915514, -0.39604546])

        return p_sig(sig), p_bak(bak), p_ovr(ovr)

    def __call__(self, audio, sr=16000):
        desired_len = 144160
        
        while len(audio) < desired_len:
            audio = np.append(audio, audio)
        
        hop_len_samples = sr
        num_hops = max(1, int(np.floor((len(audio) - desired_len) / hop_len_samples)) + 1)
        
        predicted_mos_p808_seg_raw = [] 
        predicted_mos_sig_seg_raw = []
        predicted_mos_bak_seg_raw = []
        predicted_mos_ovr_seg_raw = []

        for idx in range(num_hops):
            start_idx = int(idx * hop_len_samples)
            end_idx = start_idx + desired_len
            audio_seg = audio[start_idx:end_idx]
            
            if len(audio_seg) < desired_len:
                audio_seg = np.pad(audio_seg, (0, desired_len - len(audio_seg)), mode='constant')

            input_features = np.array(audio_seg).astype('float32')[np.newaxis, :]
            p808_input_features = self.audio_melspec(audio=audio_seg[:-160]).astype('float32')[np.newaxis, :, :]

            current_frames = p808_input_features.shape[1]
            if current_frames < 900:
                p808_input_features = np.pad(p808_input_features, ((0, 0), (0, 900 - current_frames), (0, 0)), mode='edge')
            elif current_frames > 900:
                p808_input_features = p808_input_features[:, :900, :]

            oi = {self.primary_input_name: input_features}
            p808_oi = {self.p808_input_name: p808_input_features}

            p808_mos = self.p808_onnx_sess.run(None, p808_oi)[0][0][0]
            mos_sig_raw, mos_bak_raw, mos_ovr_raw = self.onnx_sess.run(None, oi)[0][0]

            predicted_mos_p808_seg_raw.append(p808_mos)
            predicted_mos_sig_seg_raw.append(mos_sig_raw)
            predicted_mos_bak_seg_raw.append(mos_bak_raw)
            predicted_mos_ovr_seg_raw.append(mos_ovr_raw)

        if len(predicted_mos_sig_seg_raw) == 0:
            return 0.0, 0.0, 0.0, 0.0

        return (np.mean(predicted_mos_p808_seg_raw), 
                np.mean(predicted_mos_sig_seg_raw), 
                np.mean(predicted_mos_bak_seg_raw), 
                np.mean(predicted_mos_ovr_seg_raw))


def evaluate_folder(folder_path, compute_score_obj, clean_dir=CLEAN_DIR, skip_seconds=0.7):
    files = glob.glob(os.path.join(folder_path, '*.wav'))
    if not files:
        print(f"⚠️ 警告: 在 {folder_path} 中没有找到 .wav 文件！")
        return None

    results = []
    
    def process_file(f):
        try:
            # 1. 读取待评测音频 (Degraded/Enhanced)
            audio_est, sr = sf.read(f)
            if len(audio_est.shape) > 1: audio_est = audio_est[:, 0]
            if sr != 16000:
                audio_est = librosa.resample(audio_est, orig_sr=sr, target_sr=16000)
                sr = 16000
            
            # 2. 读取对应的纯净音频 (Clean Reference)
            basename = os.path.basename(f)
            clean_path = os.path.join(clean_dir, basename)
            
            has_reference = False
            si_snr_val = np.nan
            stoi_val = np.nan
            
            if os.path.exists(clean_path):
                audio_clean, sr_clean = sf.read(clean_path)
                if len(audio_clean.shape) > 1: audio_clean = audio_clean[:, 0]
                if sr_clean != 16000:
                    audio_clean = librosa.resample(audio_clean, orig_sr=sr_clean, target_sr=16000)
                has_reference = True
            else:
                # 如果没找到参考语音，说明可能路径配错了，就不算客观指标
                pass
                
            # 3. 切除前端处理 (可选，主要针对流式模型的稳态评估)
            skip_samples = int(skip_seconds * sr)
            if len(audio_est) > skip_samples:
                audio_est_eval = audio_est[skip_samples:]
                if has_reference:
                    audio_clean_eval = audio_clean[skip_samples:]
            else:
                audio_est_eval = audio_est[int(len(audio_est)*0.75):] 
                if has_reference:
                    audio_clean_eval = audio_clean[int(len(audio_clean)*0.75):]

            # 4. 计算指标
            # 4.1 DNSMOS
            p808, sig, bak, ovr = compute_score_obj(audio_est_eval, sr=16000)
            sig, bak, ovr = compute_score_obj.get_polyfit_val(sig, bak, ovr)
            
            # 4.2 SI-SNR & STOI
            if has_reference:
                # 保证计算评估指标时，两者长度严格一致
                min_l = min(len(audio_est_eval), len(audio_clean_eval))
                est_eval_sync = audio_est_eval[:min_l]
                clean_eval_sync = audio_clean_eval[:min_l]
                
                si_snr_val = calculate_si_snr(est_eval_sync, clean_eval_sync)
                stoi_val = stoi(clean_eval_sync, est_eval_sync, sr, extended=False)

            return {
                'filename': basename, 
                'P808': p808, 
                'SIG': sig, 'BAK': bak, 'OVR': ovr,
                'SI-SNR': si_snr_val, 'STOI': stoi_val
            }
        except Exception as e:
            print(f"\n❌ 处理文件 [{os.path.basename(f)}] 时崩溃！详细追踪如下：")
            traceback.print_exc()
            return None

    # 用线程池跑
    with ThreadPoolExecutor(max_workers=8) as executor:
        for res in tqdm(executor.map(process_file, files), total=len(files), desc=f"评测 {os.path.basename(folder_path)}"):
            if res is not None:
                results.append(res)
            
    df = pd.DataFrame(results)
    
    if df.empty:
        print(f"\n[{folder_path}] 评测失败：没有任何文件处理成功。")
        return None
        
    print(f"\n[{folder_path}] 稳态平均评分 (已切除前 {skip_seconds}s):")
    print(f"⭐ P.808 (综合质量): {df['P808'].mean():.3f}")
    print(f"⭐ SIG (语音质量)  : {df['SIG'].mean():.3f}")
    print(f"⭐ BAK (背景去噪)  : {df['BAK'].mean():.3f}")
    print(f"⭐ OVR (整体听感)  : {df['OVR'].mean():.3f}")
    # 打印新增的有参考指标 (如果能找到 clean 文件的话)
    if not df['SI-SNR'].isna().all():
        print(f"📈 SI-SNR (尺度不变性信噪比): {df['SI-SNR'].mean():.2f} dB")
        print(f"📈 STOI (短时客观可懂度): {df['STOI'].mean():.4f}")
    print("")
    
    return df

if __name__ == "__main__":
    PRIMARY_MODEL = 'sig_bak_ovr.onnx' 
    P808_MODEL = 'model_v8.onnx'       
    
    if not os.path.exists(PRIMARY_MODEL) or not os.path.exists(P808_MODEL):
        print("❌ 找不到 ONNX 模型文件！请确认路径。")
        exit(1)
        
    if not os.path.exists(CLEAN_DIR):
        print(f"⚠️ 警告: 找不到参考语音目录 {CLEAN_DIR}，SNR 和 STOI 结果将为空 (NaN)。")
        
    dnsmos = ComputeScore(PRIMARY_MODEL, P808_MODEL)
    
    folders_to_eval = {
        "Noisy": "/root/autodl-tmp/fixed_dns_dataset_20k/val/noisy",
        "GTCRN": "gtcrn_inference",
        "StreamGTCRN_Ours": "tcn_inference"
    }
    
    all_summary = []
    
    for model_name, folder_path in folders_to_eval.items():
        if os.path.exists(folder_path):
            df = evaluate_folder(folder_path, dnsmos, clean_dir=CLEAN_DIR, skip_seconds=0.0) 
            if df is not None:
                csv_path = f"Evaluation_results_{model_name}.csv"
                df.to_csv(csv_path, index=False)
                
                # 汇总表格加入新指标
                all_summary.append({
                    "Model": model_name,
                    "P808": df['P808'].mean(),
                    "SIG": df['SIG'].mean(),
                    "BAK": df['BAK'].mean(),
                    "OVR": df['OVR'].mean(),
                    "SI-SNR": df['SI-SNR'].mean(),
                    "STOI": df['STOI'].mean()
                })
        else:
            print(f"⚠️ 文件夹不存在，跳过: {folder_path}")

    if all_summary:
        print("\n" + "="*80)
        print("🎯 最终对比大表 (Final Performance Table)")
        print("="*80)
        summary_df = pd.DataFrame(all_summary).round(3)
        # 调整列的顺序
        summary_df = summary_df[['Model', 'SI-SNR', 'STOI', 'P808', 'SIG', 'BAK', 'OVR']]
        print(summary_df.to_markdown(index=False))
        print("="*80)