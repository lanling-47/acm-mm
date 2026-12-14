# Qualcomm AI Hub 验证 Skill

这是 `lanling-47/acm-mm` 仓库中专用于交付 skill 的独立分支 `codex/qualcomm-aihub-skill`。本分支单独保存 skill 源码、安装包及使用说明，与训练代码和完整实验记录分开维护。

## 下载与目录

- [下载 Skill 安装包](deliverables/qualcomm-aihub-validation.zip)
- [查看 SKILL.md](qualcomm-aihub-validation/SKILL.md)
- [验证流程与输入协议](qualcomm-aihub-validation/references/workflow.md)
- [已验证案例及限制](qualcomm-aihub-validation/references/local-validation.md)
- [Windows Python 3.11 依赖记录](qualcomm-aihub-validation/references/requirements-windows-py311.txt)
- [完整实验交付](https://github.com/lanling-47/acm-mm/tree/codex/aihub-validation-handoff/aihub-validation)

```text
qualcomm-aihub-validation/
  SKILL.md
  agents/openai.yaml
  references/
  scripts/
deliverables/
  qualcomm-aihub-validation.zip
  SHA256SUMS.txt
README.md
LICENSE
```

## 能做什么

Skill 提供 AI Hub SDK 认证、本地 ONNX 和输入检查、云端编译、真机推理与性能下载、逐输出误差比较、任务恢复，以及可选的流式缓存递归验证。随附 GTCRN 合成输入生成和形状元数据修复脚本，使用其他模型时需要准备对应的输入和状态映射。

## 安装到 Codex

先下载 ZIP 并解压，或只克隆本分支。

```powershell
git clone --single-branch --branch codex/qualcomm-aihub-skill https://github.com/lanling-47/acm-mm.git aihub-skill-handoff
Set-Location aihub-skill-handoff
```

在下载目录执行以下命令。已有同名 skill 时先比较版本，避免覆盖本地修改。

```powershell
$Destination = Join-Path $HOME '.codex\skills\qualcomm-aihub-validation'
if (Test-Path -LiteralPath $Destination) { throw '已有同名 skill，请先比较后合并。' }
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Destination) | Out-Null
Copy-Item -LiteralPath .\qualcomm-aihub-validation -Destination $Destination -Recurse
```

若只下载了安装 ZIP，将里面的 `qualcomm-aihub-validation` 文件夹复制到上述位置即可。安装后新开 Codex 会话，使用下列请求调用。

```text
使用 $qualcomm-aihub-validation 验证我的 ONNX 模型。
模型路径为 <模型路径>，输入 NPZ 为 <输入路径>。
请先做本地检查，再查询可用设备，执行真机推理并报告逐输出误差。
```

## 运行环境与认证

Skill 本身不附带 Python 环境和用户凭据。以下为本次案例使用的 Windows Python 3.11 依赖记录，新机器仍应验证可安装性及实际本地推理。

```powershell
py -3.11 -m venv .venv
$Python = Join-Path $PWD '.venv\Scripts\python.exe'
& $Python -m pip install -r .\qualcomm-aihub-validation\references\requirements-windows-py311.txt
& $Python -m pip check
& $Python -m unittest discover -s .\qualcomm-aihub-validation\scripts -p test_validation.py -v
& $Python .\qualcomm-aihub-validation\scripts\connect_aihub.py --configure
& $Python .\qualcomm-aihub-validation\scripts\connect_aihub.py --check
```

`--configure` 隐藏输入接收者自己的 API token，保存在用户目录的 SDK 配置中。网页登录和 SDK 认证分别管理。随后提交云端任务时会上传指定模型和测试张量，运行前应确认模型、数据和设备范围。

通用验证参数可通过以下命令查看，完整操作见 workflow.md。

```powershell
& $Python .\qualcomm-aihub-validation\scripts\validate_aihub.py --help
```

## 实际验证状态

2026-12-14 的案例自主选用了已有 GTCRN ONNX，训练权重来源尚未核验，输入为固定种子合成音频。Galaxy S23 上的 ONNX Runtime CPU 路径通过了 6 组快照与 3 步真实缓存递归检查。QNN NPU 和 QAIRT NPU 路径的数值精度均未通过，失败证据保存在完整实验交付分支。

新版 GCRR-HF 尚待独立真机验证。本 skill 的案例不覆盖正式人声质量、长序列稳定性、真实门控收益、端到端音频耗时和功耗。NPU 精度失败的性能记录不能用于支持有效加速结论。

## 文件校验

安装包 SHA256 见 `deliverables/SHA256SUMS.txt`。压缩包内的 `PACKAGE_SHA256.json` 记录每个文件的 SHA256。

```powershell
Get-FileHash -LiteralPath .\deliverables\qualcomm-aihub-validation.zip -Algorithm SHA256
```

本分支不包含 ONNX 权重、原始实验输出或账号凭据。需要完整案例时访问上方完整实验交付链接。
