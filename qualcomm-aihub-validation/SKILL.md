---
name: qualcomm-aihub-validation
description: Validate ONNX models on Qualcomm AI Hub Workbench through compilation, real-device inference, profiling, local output comparison, and optional recursive streaming-state checks. Use when connecting local experiments to AI Hub or diagnosing deployment failures.
---

# Qualcomm AI Hub 真机验证

将本地模型验证为具有可复现实验记录的 AI Hub 真机任务。交付源模型和输入哈希、设备与运行时信息、任务链接、原始 profile、逐输出数值误差及明确的通过状态。

## 执行要点

- 先确定用户要验证的模型、输入和目标设备。用户授权真机验证后可在该范围内上传模型与测试张量。若用户只要求分析，先做本地检查。不要上传无关数据。
- 区分网页登录与本地 SDK 认证。令牌仅保存到 SDK 用户配置或用户指定的凭据存储，避免输出到聊天、命令参数、日志和交付压缩包。`scripts/connect_aihub.py` 支持隐藏输入和设备查询。
- 查询当前设备列表，使用准确名称和系统版本。不要从旧记录推定设备仍可用。
- 在独立环境导入并实际执行 ONNX Runtime，运行 `pip check`。安装成功与依赖检查均不能替代一次运行验证。
- 在上传前运行 ONNX `full_check=True`，检查固定输入形状、名称、dtype、有限数值与本地输出。动态模型可先按项目协议导出固定形状，随附通用验证脚本要求固定输入。
- 使用用户指定的后端。没有指定时根据目的选择并说明，检查原始 profile 的实际算子落点。ONNX 或 TFLite 配置 NPU 时仍可能发生 CPU 回退。
- 记录任务后再等待。超时后复用输出目录中的任务 ID 继续，避免重复提交。编译失败应先读日志，再选择有依据的修复。更换模型、运行时、输入或阈值时使用新实验目录。
- 单次调用数值验证与连续流式验证分别报告。流式验证必须把设备返回的缓存传到下一次设备调用，并与本地独立推进的状态比较。
- 合成张量只支持部署正确性验证。语音质量实验还需要正式音频、预处理协议、参考音频及质量指标。功耗和端到端延迟仅在实际测量覆盖时报告。

## 可复用脚本

阅读 [references/workflow.md](references/workflow.md) 获取输入格式、命令、阈值选择与失败恢复。

- `scripts/validate_aihub.py` 完成本地检查、编译、推理与 profile 下载、逐输出比较、断点恢复及可选流式递归验证。默认容差属于部署示例，应在运行前根据数值精度与任务误差要求确定。
- `scripts/prepare_gtcrn.py` 为特定 GTCRN 四输入模型生成固定种子的合成频谱和非零历史状态。其他模型需要按其输入协议准备 NPZ。
- `scripts/repair_onnx_metadata.py` 适用于中间 `value_info` 声明冲突。保留原文件，在副本中重推形状并验证给定样本逐输出完全一致。它不修复真实计算或算子兼容问题。
- `scripts/test_validation.py` 测试比较逻辑与本地输入校验，无需云端任务。
- `scripts/summarize_profile.py` 按原始 JSON 字段路径列出时间、内存、计算单元和版本等信息，保留字段名中的单位，不推测未提供的功耗。
- `scripts/summarize_runs.py` 从已保存的多个实验目录生成通过状态、误差、性能和任务链接汇总，不提交云端任务。

## 验收与报告

以任务实际成功、结果下载成功和数值检查结果为依据。提交成功或编译成功不足以宣称全流程通过。精度不通过时报告失败输出、绝对和归一化误差，保持原判据并调查原因。

保留原始 profile，提取延迟、峰值内存、实际计算单元与框架版本时携带单位和字段路径。profile 未提供功耗时明确留空。多次调用通过不自动证明整段语音长期状态稳定，也不证明动态门控确实跳过计算。

完成后说明模型来源、输入类型、实际后端、验证帧数、数值判据及仍未验证的内容。当地环境和已验证案例见 [references/local-validation.md](references/local-validation.md)。
