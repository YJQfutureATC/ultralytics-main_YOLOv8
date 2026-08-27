param(
    [string]$EnvironmentPath = ".venv-pose"
)

$ErrorActionPreference = "Stop"
$resolvedEnvironmentPath = [System.IO.Path]::GetFullPath(
    (Join-Path (Get-Location) $EnvironmentPath)
)
$venvPython = Join-Path $resolvedEnvironmentPath "Scripts\python.exe"
$condaPython = Join-Path $resolvedEnvironmentPath "python.exe"
$environmentPython = if (Test-Path -LiteralPath $venvPython) {
    $venvPython
} elseif (Test-Path -LiteralPath $condaPython) {
    $condaPython
} else {
    $null
}
$pythonLauncher = Get-Command py -ErrorAction SilentlyContinue
if (-not $environmentPython) {
    if ($pythonLauncher) {
        & $pythonLauncher.Source -3.11 -m venv $resolvedEnvironmentPath
        $environmentPython = $venvPython
    }
    else {
        $condaLauncher = Get-Command conda -ErrorAction Stop
        & $condaLauncher.Source create --prefix $resolvedEnvironmentPath python=3.11 pip -y
        $environmentPython = $condaPython
    }
}
& $environmentPython -m pip install --upgrade pip setuptools wheel
& $environmentPython -m pip install -r "deployment\requirements-gpu-cu128.txt"
& $environmentPython -m pip install -e .
& $environmentPython -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
& $environmentPython -m pip install -r "deployment\requirements-tensorrt.txt"
& $environmentPython -c "import tensorrt; print('TensorRT', tensorrt.__version__)"
Write-Host "GPU pose environment is ready at $resolvedEnvironmentPath"
