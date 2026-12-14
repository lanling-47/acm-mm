param(
    [string]$Python = 'python',
    [string]$Proxy = '',
    [string]$RunName = 'gtcrn-s23-onnx-cpu',
    [ValidateSet('onnx-cpu','qnn-npu','qairt-npu')]
    [string]$Backend = 'onnx-cpu'
)
$ErrorActionPreference = 'Stop'
if ($Proxy) {
    # These variables affect this PowerShell process and its children only.
    $env:HTTPS_PROXY = $Proxy
    $env:HTTP_PROXY = $Proxy
}
$env:PYTHONIOENCODING = 'utf-8'
$Root = $PSScriptRoot
$CompileOptions = '--target_runtime onnx --compute_unit cpu'
$InferenceOptions = '--compute_unit cpu --max_profiler_iterations 100'
if ($Backend -ne 'onnx-cpu') {
    $CompileOptions = '--target_runtime qnn_dlc --compute_unit npu'
    $InferenceOptions = '--compute_unit npu --max_profiler_iterations 100'
    if ($Backend -eq 'qairt-npu') { $CompileOptions += ' --use_qairt_onnx_converter' }
    if ($RunName -eq 'gtcrn-s23-onnx-cpu') {
        throw 'Choose a separate RunName for a different backend.'
    }
}
& $Python (Join-Path $Root 'validate_aihub.py') `
    --model (Join-Path $Root 'models\gtcrn_shapes_fixed.onnx') `
    --inputs (Join-Path $Root 'inputs\gtcrn-synthetic\inputs.npz') `
    --state-map (Join-Path $Root 'inputs\gtcrn-synthetic\state_map.json') `
    --stream-steps 3 `
    --device 'Samsung Galaxy S23' --os '13' `
    --compile-options $CompileOptions --inference-options $InferenceOptions `
    --out (Join-Path $Root "outputs\$RunName")
if ($LASTEXITCODE -ne 0) {
    throw "Validation exited with code $LASTEXITCODE. Review the saved report and job links."
}
