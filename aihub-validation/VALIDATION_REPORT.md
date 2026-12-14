# Qualcomm AI Hub 真机验证报告

本次于 2026-12-14 在用户已授权的账号中执行。已完成 SDK 认证、设备查询、源模型检查、修复副本验证、云端编译、Galaxy S23 真机推理、性能下载和逐输出数值检查。递归缓存测试与任务恢复的最终验收记录见本文末尾。

## 核心结论

ONNX Runtime CPU 路径的 6 组快照和 3 步缓存递归全部通过，并已复用原任务完成恢复验证。QNN/NPU 默认转换和 QAIRT 转换均能执行，但输出存在明显误差，数值验收失败。NPU 失败证据已保留，当前不能据此报告可用的 NPU 加速收益。

本次自主选择了已有 GTCRN ONNX 作为验证案例。源文件为 `G:\QNN\out\gtcrn_simple.onnx`，训练权重来源尚未核验。新版 GCRR-HF 尚未经过本报告中的真机验收。输入由固定种子合成波形生成，没有上传录制人声。

## 设备与软件

| 项目 | 本次配置 |
|---|---|
| 设备 | Samsung Galaxy S23，SM-S911U1 |
| 系统 | Android 13 |
| 芯片 | Snapdragon 8 Gen 2，SM8550，Hexagon v73 |
| AI Hub SDK | qai-hub 0.60.0 |
| 服务版本 | aihub-2026.12.03.0 |
| 本地参考 | ONNX Runtime 1.20.1，CPUExecutionProvider |
| 本地 ONNX / NumPy | 1.23.2 / 1.26.4 |
| QNN 日志版本 | QAIRT 2.51.0，libQnnHtp 5.51.0 |
| 环境隔离 | `D:\Job_search\.venv-aihub`，原训练环境未修改 |

SDK 认证后实际获取了 77 条设备记录。用户凭据仅保留在用户目录的 `.qai_hub/client.ini`，交付包不包含凭据。网络仅在命令进程使用已有本地代理，没有更改系统代理或 VPN。

## 模型、预处理与判据

四个 float32 输入如下。NPZ 另加第一维 N 表示独立调用数，模型自身 batch 维保持不变。

| 输入 | ONNX 形状 | 对应输出 |
|---|---|---|
| mix | [1,257,1,2] | enh |
| conv_cache | [2,1,16,16,33] | conv_cache_out |
| tra_cache | [2,3,1,1,16] | tra_cache_out |
| inter_cache | [2,1,33,16] | inter_cache_out |

6 帧输入采用 16 kHz、512 点 FFT、256 点 hop、sqrt periodic Hann、左补 256 点、center=False。合成信号含 220 Hz、5.4 kHz、随机噪声和末尾静音新 hop。最后一帧仍包含前一 hop 的历史信号。

快照数据的后续缓存由本地模型依次生成。独立递归测试则把设备第 t 步输出的三个缓存回填到第 t+1 步设备输入，本地参考独立推进，避免将本地缓存替代设备缓存。

所有输出须形状相同且数值有限，同时满足 `allclose(atol=0.002, rtol=0.02)` 和 NRMSE≤0.02。NRMSE 为 RMSE 除以参考 RMS，分母下限为 1e-12。此处属于预设部署容差，正式任务应按精度与质量需求重新确定。没有为 NPU 结果放宽判据。

## 已处理的导出问题

原始 ONNX 的中间 `value_info` 声明存在标量与六维形状冲突，首次编译任务 [jgojn1w45](https://workbench.aihub.qualcomm.com/jobs/jgojn1w45/) 失败。

保留原导出，在副本中删除 422 个中间形状声明并严格重新推断，随后通过 `onnx.checker.check_model(full_check=True)`。计算节点和权重保持不变，6 组输入所有输出与原导出逐位相同，最大绝对误差为 0。

- 原导出副本位于 `models/gtcrn_original.onnx`。
- 修复副本位于 `models/gtcrn_shapes_fixed.onnx`，大小 532,377 字节。
- 修复模型 SHA256 为 `89806b05e44f7a743522667f12e637a5ee392938607d9626338b6d713b399b45`。
- 输入 NPZ SHA256 为 `4bec1f5c965f2a44295625ed29ef373b96a916d26f42c83d6f497cebc283e75a`。
- 修复记录位于 `models/gtcrn_shapes_fixed.repair.json`。

## 快照数值结果

以下为 6 组输入整体误差，每个缓存单独验收。

| 路径 | 输出 | 最大绝对误差 | NRMSE | 判定 |
|---|---|---:|---:|---|
| ONNX CPU | enh | 1.096725e-5 | 1.244368e-6 | 通过 |
| ONNX CPU | conv_cache_out | 1.001358e-5 | 3.421306e-7 | 通过 |
| ONNX CPU | tra_cache_out | 1.094071e-6 | 2.835654e-7 | 通过 |
| ONNX CPU | inter_cache_out | 2.160668e-6 | 4.275246e-7 | 通过 |
| QNN NPU | enh | 7.785756 | 0.924703 | 失败 |
| QNN NPU | conv_cache_out | 15.278232 | 0.744277 | 失败 |
| QNN NPU | tra_cache_out | 1.999432 | 1.929731 | 失败 |
| QNN NPU | inter_cache_out | 1.599014 | 1.041511 | 失败 |
| QAIRT NPU | enh | 7.785756 | 0.924703 | 失败 |
| QAIRT NPU | conv_cache_out | 15.278232 | 0.744277 | 失败 |
| QAIRT NPU | tra_cache_out | 1.999432 | 1.929731 | 失败 |
| QAIRT NPU | inter_cache_out | 1.599014 | 1.041511 | 失败 |

同模型同输入的 CPU 对照通过，两种 NPU 转换未消除误差。该证据将后续排查范围集中到 QNN 转换及 NPU 执行差异，尚无法断定具体责任算子或底层缺陷。NPU 默认路径的三个递归调用也均已执行，整体递归精度失败。QAIRT 路径在快照失败后没有继续提交递归任务。

## 原始性能结果及口径

| 路径 | SDK estimated 时延 | 记录样本中位数 | 记录样本 P95 | SDK peak memory | 算子详情计算单元 |
|---|---:|---:|---:|---:|---|
| ONNX CPU | 0.505 ms | 0.705 ms | 1.58175 ms | 101,666,816 B | CPU 301 条 |
| QNN NPU，精度失败 | 1.286 ms | 1.3295 ms | 1.40775 ms | 102,191,104 B | NPU 7183 条 |
| QAIRT NPU，精度失败 | 1.316 ms | 1.356 ms | 1.490 ms | 104,751,104 B | NPU 7183 条 |

每组 `all_inference_times` 包含 96 个记录值。中位数和 P95 由该数组计算，P95 使用 NumPy 默认线性插值。SDK estimated 字段与中位数分别保留，单位依据 SDK 0.60.0 的 `InferenceJobSummary` 定义及日志 `t = ... us` 核实。

计算单元计数是原始 profile 详情记录数，包含图节点和运行时展开记录，不能直接解释为原始网络层数。内存采用 SDK `estimated_inference_peak_memory` 原始口径，不代表模型权重大小或模型独占内存。

本表是本次任务性能记录，不构成不同后端的公平效率排名。NPU 精度失败，相关时延不可用于支持有效加速主张。未测功耗，未测包含采集、STFT、OLA、主机调度的端到端音频时延。

## 可追溯任务

| 路径 | 编译 | 快照推理及 profile |
|---|---|---|
| ONNX CPU | [j5mj6wky5](https://workbench.aihub.qualcomm.com/jobs/j5mj6wky5/) | [jgnjm9wvp](https://workbench.aihub.qualcomm.com/jobs/jgnjm9wvp/) |
| QNN NPU | [jgjj20y7g](https://workbench.aihub.qualcomm.com/jobs/jgjj20y7g/) | [jpejwrx75](https://workbench.aihub.qualcomm.com/jobs/jpejwrx75/) |
| QAIRT NPU | [jprz247v5](https://workbench.aihub.qualcomm.com/jobs/jprz247v5/) | [jp1rwdmk5](https://workbench.aihub.qualcomm.com/jobs/jp1rwdmk5/) |

QNN NPU 递归任务依次为 [jp4zdx4qg](https://workbench.aihub.qualcomm.com/jobs/jp4zdx4qg/)、[jp8lm3kzg](https://workbench.aihub.qualcomm.com/jobs/jp8lm3kzg/)、[j5wj3d0jg](https://workbench.aihub.qualcomm.com/jobs/j5wj3d0jg/)。CPU 递归任务依次为 [jprz24mv5](https://workbench.aihub.qualcomm.com/jobs/jprz24mv5/)、[jp4zdx7lg](https://workbench.aihub.qualcomm.com/jobs/jp4zdx7lg/)、[jp22971mp](https://workbench.aihub.qualcomm.com/jobs/jp22971mp/)。

## 交付与适用范围

已安装 skill `qualcomm-aihub-validation`，包含认证、本地检查、输入生成、元数据修复、真机编译推理、性能提取、输出比较、任务恢复和缓存递归脚本。8 项离线测试通过，skill 结构验证通过，独立环境 `pip check` 通过。

当前验证只覆盖少量合成帧的部署行为。正式论文仍需要核验训练权重、换用正式人声测试集、长序列缓存稳定性、增强质量指标、真实门控跳过、端到端耗时和独立功耗测量。对于 GCRR-HF，还应按基础分支、细化分支与调度器分别导出和验证。

## 最终流程验收

| 检查 | 实际结果 |
|---|---|
| SDK 认证和设备查询 | 通过，获取 77 条设备记录 |
| 修复副本严格 ONNX 检查 | 通过 |
| 修复前后 6 帧输出一致性 | 逐位一致，最大误差 0 |
| CPU 6 组快照 × 4 个输出 | 全部通过 |
| CPU 3 步递归 × 4 个输出 | 全部通过 |
| CPU 相同命令恢复 | 复用编译、快照和 3 个递归任务，退出码 0，无新增任务 |
| QAIRT NPU 相同命令恢复 | 复用原任务，保持失败结论，Python 退出码 2，无新增任务 |
| QNN NPU 3 步递归 | 执行完成，数值验收失败 |
| 已安装 skill 脚本本地预检 | 通过，未提交云端任务 |
| 离线行为测试 | 8 项通过 |
| skill 结构验证 | 通过 |
| 独立环境依赖检查 | 通过 |

两个复跑案例均下载源编译模型核对 SHA256，并核对设备、系统、编译参数及实验 manifest。断点恢复后重新下载和校验输出，不会将提交成功当成数值通过。
