# Qualcomm AI Hub 真机验证交付

本目录交付可复用验证脚本、Codex skill 和 2026-12-14 的 Galaxy S23 实验记录。原训练代码保持原样。

## 验收状态

| 项目 | 结果 |
|---|---|
| 案例模型 | 已有 GTCRN ONNX，训练权重来源尚未核验 |
| ONNX Runtime CPU | 6 组快照及 3 步真实缓存递归全部通过 |
| QNN NPU / QAIRT NPU | 已执行，数值精度均未通过 |
| 测试输入 | 固定种子的 16 kHz 合成波形，6 帧，无录制人声 |
| 新版 GCRR-HF | 尚未进行本交付中的真机验收 |
| 未覆盖 | 正式语音质量、长序列稳定性、真实门控收益、端到端音频耗时、功耗 |

CPU profile 的 SDK estimated 为 0.505 ms，记录样本中位数为 0.705 ms。两者口径不同。NPU 精度失败，其性能记录不能用于论证有效加速。

完整结论、误差、软件版本和任务链接见 [VALIDATION_REPORT.md](VALIDATION_REPORT.md)。机器可读汇总见 [RESULTS.json](RESULTS.json) 和 [CPU_STREAM_SUMMARY.json](CPU_STREAM_SUMMARY.json)。AI Hub 任务页可能需要原账号权限，压缩包内已保存离线证据。

## 给同门的交付文件

- [完整实验包](deliverables/aihub-gtcrn-validation-handoff.zip) 包含脚本、两份 ONNX、合成输入、原始 profile、设备输出、任务 ID、转换日志和逐输出验收结果。
- [独立 skill 安装包](deliverables/qualcomm-aihub-validation.zip) 包含 SKILL.md、参考说明和可复用脚本。
- [包校验记录](deliverables/package-verification.json) 包含压缩包 SHA256。每个压缩包内另有 PACKAGE_SHA256.json，可逐文件校验。
- [skill 源码](../skills/qualcomm-aihub-validation/SKILL.md) 可直接审阅。

模型及原始记录集中在完整实验包中，避免在 Git 中重复存放。未打包 SDK 凭据、GitHub 凭据、无关模型清单及本机设备查询缓存。历史报告中的绝对路径仅说明当时的实验来源，运行脚本使用相对目录。

## 在新电脑运行

以下命令从仓库的 `aihub-validation` 目录执行。完整实验包内部有 `aihub-validation/` 顶层目录，因此解压到仓库根目录即可恢复 `models/`、`inputs/` 和 `outputs/`。

```powershell
Expand-Archive -LiteralPath .\deliverables\aihub-gtcrn-validation-handoff.zip -DestinationPath .. -Force
py -3.11 -m venv .venv
$Python = Join-Path $PWD '.venv\Scripts\python.exe'
& $Python -m pip install -r .\requirements.lock.txt
& $Python -m pip check
& $Python -m unittest discover -s . -p test_validation.py -v
```

依赖锁定文件记录了本次 Windows Python 3.11 环境。新电脑仍需验证依赖可安装、ONNX Runtime 可导入和本地推理可执行。

先做本地预检，此命令不提交云端任务。

```powershell
& $Python .\validate_aihub.py --model .\models\gtcrn_shapes_fixed.onnx --inputs .\inputs\gtcrn-synthetic\inputs.npz --state-map .\inputs\gtcrn-synthetic\state_map.json --stream-steps 3 --device 'Samsung Galaxy S23' --os '13' --out .\outputs\colleague-preflight --prepare-only
```

使用接收者自己的 AI Hub API token，隐藏输入并验证认证。浏览器登录与 SDK 认证分别管理。此后运行会向账号提交模型和测试张量。

```powershell
& $Python .\connect_aihub.py --configure
& $Python .\connect_aihub.py --check
.\run_gtcrn_validation.ps1 -Python $Python -RunName 'colleague-s23-cpu' -Backend 'onnx-cpu'
```

设备名称及系统应以当前账号查询结果为准。本案例默认 Galaxy S23 / Android 13，可在启动脚本或通用验证命令中调整。需要现有本地代理时可追加 `-Proxy 'http://127.0.0.1:7890'`，地址应按接收者实际环境设置。

新的复现实验使用新的 RunName。原 outputs 中的任务属于原实验账号，接收者可能无权访问。相同账号、相同参数和输出目录可以复用已记录的任务，脚本会检查 manifest，配置变化须另设目录。

NPU 路径仅供复现与排错，预期仍可能返回精度失败的退出码 2。

```powershell
.\run_gtcrn_validation.ps1 -Python $Python -RunName 'colleague-s23-qnn' -Backend 'qnn-npu'
.\run_gtcrn_validation.ps1 -Python $Python -RunName 'colleague-s23-qairt' -Backend 'qairt-npu'
```

## 安装 skill

在仓库根目录执行，将 skill 放入接收者自己的 Codex skills 目录。目标不存在时执行复制，已有同名 skill 时先比较内容再合并。

```powershell
$Destination = Join-Path $HOME '.codex\skills\qualcomm-aihub-validation'
if (Test-Path -LiteralPath $Destination) { throw '已有同名 skill，请先比较后合并。' }
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Destination) | Out-Null
Copy-Item -LiteralPath .\skills\qualcomm-aihub-validation -Destination $Destination -Recurse
```

安装后新开 Codex 会话，使用 `$qualcomm-aihub-validation` 调用。通用输入协议、缓存映射、断点恢复及误差解释见 [workflow.md](../skills/qualcomm-aihub-validation/references/workflow.md)。

## 接入 GCRR-HF

1. 从训练检查点导出固定形状的基础分支和细化分支，显式列出缓存输入输出并记录权重来源。
2. 按真实 STFT 协议准备输入 NPZ 及状态映射，先完成本地逐输出参考。
3. 分别验证各分支的快照与递归缓存，再测主机门控调度。必须确认关闭细化分支时确实跳过计算。
4. 增加正式人声数据的质量与 4–8 kHz 高频指标，测长音频状态稳定性、端到端耗时和功耗。
5. 保留本例 NPU 失败证据，在定位并修复误差后重新验收。

## 重新打包

恢复完整实验包后，运行 `python package_handoff.py`。它仅打包明确列出的脚本、skill 及实验目录，排除缓存和凭据配置。公开发布前仍应单独检查新增文件及日志中的敏感信息。
