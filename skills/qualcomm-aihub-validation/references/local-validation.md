# 本机验证案例

## 范围和环境

本案例于 2026-12-14 执行，完整报告位于 `D:\Job_search\aihub-experiments\VALIDATION_REPORT.md`，结果位于同目录 `outputs`。这些绝对路径仅描述本机案例，其他项目应使用自己的目录。

SDK 已认证并实际查询到 77 条设备记录。使用 Python 3.11、qai-hub 0.60.0、onnx 1.23.2、onnxruntime 1.20.1、numpy 1.26.4、ml-dtypes 0.5.4。完整复现依赖保存在 `requirements-windows-py311.txt`。本机 onnxruntime 1.32.0 曾导入异常，该记录不意味着其他机器必须使用旧版本。

设备为 Samsung Galaxy S23、Android 13、Snapdragon 8 Gen 2 SM8550，Hexagon v73。目标运行时由实验明确选择，CPU 对照与 NPU 结果分开报告。

## 模型与输入

源模型为 `G:\QNN\out\gtcrn_simple.onnx`，属于现有 GTCRN 部署示例，权重来源未核验。新版 GCRR-HF 需要独立验证。

四个 float32 输入分别为 `mix [1,257,1,2]`、`conv_cache [2,1,16,16,33]`、`tra_cache [2,3,1,1,16]`、`inter_cache [2,1,33,16]`。四个输出为 `enh` 及三个带 `_out` 后缀的缓存。

原导出存在 422 个中间 `value_info` 形状声明冲突，首次编译任务 `jgojn1w45` 失败。修复后严格推断形状，计算节点和权重不变，6 组样本输出逐位相同。修复副本的 SHA256 为 `89806b05e44f7a743522667f12e637a5ee392938607d9626338b6d713b399b45`。

输入为固定种子生成的合成波形，16 kHz，512 点 FFT，256 点 hop，sqrt periodic Hann，左补 256 点。包含低频、5.4 kHz 成分、噪声及最后一个静音新 hop。6 组快照由本地参考依次推进缓存生成。递归测试则将设备输出缓存实际回填，独立推进本地参考。

## 已确认的结果

ONNX Runtime CPU 的 6 组快照和 3 步缓存递归全部通过，快照 `enh` 最大绝对误差为 `1.096725e-5`，NRMSE 为 `1.244368e-6`。任务为编译 `j5mj6wky5`、推理 `jgnjm9wvp`。递归任务依次为 `jprz24mv5`、`jp4zdx7lg`、`jp22971mp`。profile 报告 505 微秒，计算单元详情为 CPU。相同命令已复跑，源模型哈希与编译参数核对通过，复用所有任务且退出码为 0。

QNN/NPU 默认转换任务为编译 `jgjj20y7g`、推理 `jpejwrx75`，执行成功但四个输出精度未通过。`enh` 最大绝对误差约 7.785756，NRMSE 约 0.924703。性能报告 1286 微秒。使用 `--use_qairt_onnx_converter` 的任务为编译 `jprz247v5`、推理 `jp1rwdmk5`，偏差未消除，报告 1316 微秒。两组 NPU 算子详情均为 NPU。

默认 QNN 路径的 3 步递归执行完成且数值失败。QAIRT 路径复用已有任务再次校验后仍返回失败，Python 退出码为 2，没有新增任务。

上述时间采用 SDK 0.60.0 `InferenceJobSummary.estimated_inference_time` 的微秒定义，运行日志中的 `t = ... us` 与其一致。不要将 estimated 字段改称实测中位数或端到端时延。

云端服务接受并执行模型与数值验收是分开的检查。NPU 偏差仍需进一步定位，无法仅由该对照断定是某一个算子或具体编译器缺陷。

本次不提供正式语音质量、长序列稳定性、动态门控跳过收益或整机功耗结论。
