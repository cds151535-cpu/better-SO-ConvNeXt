<#
.SYNOPSIS
    一键配置或补齐 SO-ConvNeXt 全系列（2x / WT / LSK / Trans / Mamba）训练环境。

.EXAMPLE
    # 方式 1（推荐，在现有服务器上直接补齐 messm 或 RMSO-ConvNext 环境，不重装 PyTorch）：
    .\setup_so_env.ps1 -EnvName messm -PatchOnly
    .\setup_so_env.ps1 -EnvName RMSO-ConvNext -PatchOnly

.EXAMPLE
    # 方式 2（从零新建统一环境 so-all；RTX 5080 默认用 cu128，RTX 40系可改 -Cuda cu124）：
    .\setup_so_env.ps1 -EnvName so-all -PythonVersion 3.11 -Cuda cu128
#>
param(
    [string]$EnvName = "so-all",
    [string]$PythonVersion = "3.11",
    [ValidateSet("cu128", "cu124", "cu121", "cu118")]
    [string]$Cuda = "cu128",
    [switch]$PatchOnly
)

$ErrorActionPreference = "Stop"
$ReqFile = Join-Path $PSScriptRoot "requirements_so_all.txt"

if (-not $PatchOnly) {
    Write-Host "=== [1/3] 创建 conda 环境: $EnvName (Python $PythonVersion) ===" -ForegroundColor Cyan
    conda create -n $EnvName python=$PythonVersion -y
    if ($LASTEXITCODE -ne 0) { throw "conda create 失败" }

    Write-Host "=== [2/3] 安装 PyTorch ($Cuda) ===" -ForegroundColor Cyan
    conda run -n $EnvName pip install torch torchvision --index-url "https://download.pytorch.org/whl/$Cuda"
    if ($LASTEXITCODE -ne 0) { throw "PyTorch 安装失败" }
} else {
    Write-Host "=== [PatchOnly] 保留 $EnvName 内现有 PyTorch，仅补齐通用依赖 ===" -ForegroundColor Cyan
}

Write-Host "=== [3/3] 安装通用依赖 (timm / einops / matplotlib / psutil 等) ===" -ForegroundColor Cyan
conda run -n $EnvName pip install -r $ReqFile
if ($LASTEXITCODE -ne 0) { throw "requirements 安装失败" }

Write-Host "=== 环境自检 ===" -ForegroundColor Green
$checkCode = @"
import sys, torch, torchvision, timm, einops, numpy, PIL, matplotlib, psutil
print('Python     :', sys.version.split()[0])
print('PyTorch    :', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| CUDA:', torch.version.cuda)
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f'  GPU {i}    : {p.name} ({p.total_memory / 1024**3:.2f} GB)')
print('timm       :', timm.__version__)
print('einops     :', einops.__version__)
print('numpy      :', numpy.__version__)
print('matplotlib :', matplotlib.__version__)
print('psutil     :', psutil.__version__)
for mod in ('mamba_ssm', 'selective_scan_cuda_oflex', 'selective_scan_cuda_core', 'selective_scan_cuda'):
    try:
        __import__(mod)
        print('Mamba CUDA :', mod, '(OK)')
        break
    except Exception:
        pass
else:
    print('Mamba CUDA : 未检测到全局安装（运行 SO-ConvNeXt-2x-Mamba 时需在 kernels/selective_scan 下编译扩展，或使用 messm 环境）')
"@
conda run -n $EnvName python -c $checkCode
if ($LASTEXITCODE -ne 0) { throw "环境自检失败" }

Write-Host "`n全部完成！使用前执行: conda activate $EnvName" -ForegroundColor Green
