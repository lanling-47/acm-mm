# AI Hub 验证操作

## 认证与环境

官方入口为 https://workbench.aihub.qualcomm.com/ 。已登录的 Recent Jobs 页面有 SDK 配置提示。可以使用浏览器取得用户已授权使用的令牌，直接写入用户配置，全程不回显。手动输入可以运行随附 `connect_aihub.py --configure`，随后运行 `--check` 验证设备查询。

Windows 使用完整 Python 路径，避免 Microsoft Store 别名和损坏的旧虚拟环境。当前已验证环境见 local-validation.md。跨机器安装依赖后仍需要测试导入和本地推理。

网络超时可先检查现有代理并做只读连通性测试。命令进程可以复用已经配置的本地代理，不要将某台机器的端口硬编码为全局要求。未经相应授权不改动 VPN 或系统安全设置。

## 输入格式

`validate_aihub.py` 接收 NPZ，每个键必须与 ONNX 输入名称对应，数组形状为 `[N, *model_input_shape]`。这里 N 是独立调用数，模型自身的 batch 维仍在 `model_input_shape` 中。例如模型输入 `[1,257,1,2]` 对应 NPZ 数组 `[N,1,257,1,2]`。

dtype 保持一致。所有输入具有相同 N。固定形状检查会拒绝尚未确定的动态维度。输入输出若有外部权重文件，保留模型目录结构并检查上传格式，脚本 manifest 会记录顶层 initializer 外部权重的哈希。

流式模型另提供 JSON 状态映射，例如 `{"conv_cache":"conv_cache_out"}`。NPZ 中顺序保存频谱帧，首帧状态是初始状态。快照验证可包含本地参考推进产生的后续状态，递归验证则采用每次设备实际返回的状态。

## 运行

先执行 `python scripts/validate_aihub.py --help` 检查可用参数。下面为 PowerShell 示例，路径和设备需要替换为实际值。

```powershell
& $Python $Validate --model $Model --inputs $Inputs --out $Run --device 'Samsung Galaxy S23' --os '13' --prepare-only
& $Python $Validate --model $Model --inputs $Inputs --out $Run --device 'Samsung Galaxy S23' --os '13' --compile-options '--target_runtime qnn_dlc --compute_unit npu' --inference-options '--compute_unit npu --max_profiler_iterations 100'
```

若需要流式递归验证，在首次执行时追加 `--state-map $StateMap --stream-steps 3`。本案例检查一个初始状态和两个历史状态，实际帧数应按项目要求确定并增加长序列测试。每一步云端调用可能排队，往返时间不能计入模型内核时延。

容差包含 `--atol`、`--rtol`、`--max-nrmse`。通过条件为所有输出有限、形状一致、`allclose` 与 NRMSE 均满足阈值。默认示例为 0.002、0.02、0.02，不能据此假定任意量化模型合格。零参考输出尤其需要检查绝对误差，NRMSE 分母有 1e-12 下限。

本案例的 ONNX Runtime CPU 对照使用 `--compile-options '--target_runtime onnx --compute_unit cpu' --inference-options '--compute_unit cpu --max_profiler_iterations 100'`。它通过快照检查，适合区分输入或参考问题与后端差异。CPU 通过不能代替 NPU 验收。更换后端时建立新实验目录，保持数值阈值一致。

## 任务与恢复

SDK 0.60.0 的 `submit_inference_job(..., profile=True)` 同时执行推理与性能分析。未提供 inputs 时可能使用随机数据且没有输出数据，这种模式不能完成数值比较。此流程始终提交显式测试输入。

当前官方 API 文档支持的目标包含 `tflite`、`qnn_dlc`、`onnx`、`precompiled_qnn_onnx`。旧教程的 `qnn_context_binary` 不应直接套用到当前 SDK。不同运行时能力应查看实时官方文档。

任务 ID 写入 `jobs.json`。命令超时后用完全相同的参数与输出目录恢复。脚本会复用已有任务，manifest 不一致时拒绝混用结果。显式 `--compile-job` 会下载源模型核对哈希及设备，外部权重打包模型需要按其打包结构扩展校验后复用。

一次编译失败不会自动创建多个替代任务。先读实际日志，再决定是否修正导出、替换支持的运行时或保留失败结论。若服务已接收任务但本地尚未来得及保存 ID，先查 Recent Jobs，避免盲目重试。

## 结果解释

- `manifest.json` 记录源模型、输入、软件版本和预设阈值。
- `jobs.json` 记录可追溯的编译、推理和递归任务。
- `profile.json` 保存未改动的设备性能信息。
- `reference_outputs.npz` 与 `device_outputs.npz` 用于重算比较。
- `validation.json` 区分快照与递归结果，并给出逐输出误差。
- `stream_XXX_device.npz` 保留每一步设备状态输出。

设备 profile 中的调用时延通常不覆盖音频采集、STFT、OLA、主机调度和跨设备缓存传输。芯片内部算子统计与整机平均功耗不同。论文表格只填写已实际覆盖的测量内容。

SDK 0.60.0 的 `estimated_inference_time` 单位是微秒，`estimated_inference_peak_memory` 为字节。`summarize_runs.py` 另外从 `all_inference_times` 计算中位数和 NumPy 默认线性插值 P95。该中位数与 SDK estimated 字段可能不同，应分别命名。内存字段保留运行时统计口径，避免直接称为模型独占内存。

## 官方文档

- https://workbench.aihub.qualcomm.com/docs/hub/api.html
- https://workbench.aihub.qualcomm.com/docs/hub/compile_examples.html
- https://workbench.aihub.qualcomm.com/docs/hub/inference_examples.html
