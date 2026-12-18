#Requires -Version 5.1
<#
.SYNOPSIS
Create a virtual environment and install PyTorch for this project on Windows.

.DESCRIPTION
Detects an NVIDIA driver via nvidia-smi and installs a CUDA wheel (default cu124,
which supports the RTX 2080 Super). Without a GPU it installs a CPU wheel.
Pass -Torch cpu, cu121, cu124, cu126, cu128, or default to override.
The LM_TORCH_CHANNEL environment variable is used when -Torch is omitted.
#>
[CmdletBinding()]
param(
    [string]$Torch = "auto",
    [switch]$SkipVenv,
    [switch]$ForceTorch,
    [switch]$Help
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
Set-Location $Root

function Show-Usage {
    Write-Host @"
Usage: .\setup.ps1 [-Torch auto|cu124|cu121|cu126|cu128|cpu|default] [-SkipVenv] [-ForceTorch]

If activation is blocked once, run this in the same window and try again:
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
"@
}

if ($Help) {
    Show-Usage
    exit 0
}

if (-not $PSBoundParameters.ContainsKey("Torch") -and $env:LM_TORCH_CHANNEL) {
    $Torch = $env:LM_TORCH_CHANNEL
}

$allowed = @("auto", "cu128", "cu126", "cu124", "cu121", "cpu", "default")
if ($allowed -notcontains $Torch) {
    throw "Unknown torch channel '$Torch'."
}

function Invoke-Py {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$PyArgs)
    & $script:VenvPython @PyArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed ($LASTEXITCODE): $($PyArgs -join ' ')"
    }
}

if (-not $SkipVenv) {
    $venvPython = Join-Path $Root ".venv\Scripts\python.exe"
    if (-not (Test-Path $venvPython)) {
        if (Get-Command py -ErrorAction SilentlyContinue) {
            & py -3 -m venv (Join-Path $Root ".venv")
        } elseif (Get-Command python -ErrorAction SilentlyContinue) {
            & python -m venv (Join-Path $Root ".venv")
        } else {
            throw "Python 3.10+ was not found. Install it from https://www.python.org/downloads/ and enable the py launcher."
        }
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to create the virtual environment."
        }
    }
    $script:VenvPython = $venvPython
} else {
    $pythonCmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pythonCmd) {
        throw "python was not found on PATH."
    }
    $script:VenvPython = $pythonCmd.Source
}

Invoke-Py -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"
Invoke-Py -m pip install --upgrade pip

$hasNvidia = $false
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    $hasNvidia = $true
}
if ($Torch -eq "auto") {
    if ($hasNvidia) {
        $Torch = "cu124"
    } else {
        $Torch = "cpu"
    }
    Write-Host "Selected PyTorch channel: $Torch"
}

$installTorch = $true
if (-not $ForceTorch) {
    & $script:VenvPython -c "import torch" 2>$null
    if ($LASTEXITCODE -eq 0 -and $env:COLAB_RELEASE_TAG) {
        $installTorch = $false
        Write-Host "PyTorch is already installed. Pass -ForceTorch to replace it."
    }
}

if ($installTorch) {
    if ($Torch -eq "cpu") {
        Invoke-Py -m pip install --upgrade torch --index-url https://download.pytorch.org/whl/cpu
    } elseif ($Torch -eq "default") {
        Invoke-Py -m pip install --upgrade torch
    } else {
        $index = "https://download.pytorch.org/whl/$Torch"
        Invoke-Py -m pip install --upgrade torch --index-url $index
    }
}

& $script:VenvPython -m pip install -r (Join-Path $Root "requirements.txt")
if ($LASTEXITCODE -ne 0) {
    Write-Warning "Full requirements install failed. Retrying without bitsandbytes."
    Write-Warning "NF4 QLoRA needs an NVIDIA GPU and bitsandbytes. The from-scratch track does not."
    $filtered = Join-Path ([System.IO.Path]::GetTempPath()) ("requirements-nobnb-" + [guid]::NewGuid().ToString() + ".txt")
    $kept = Get-Content (Join-Path $Root "requirements.txt") | Where-Object { $_ -notmatch '^\s*bitsandbytes' }
    [System.IO.File]::WriteAllLines($filtered, $kept)
    Invoke-Py -m pip install -r $filtered
    Remove-Item $filtered -ErrorAction SilentlyContinue
}

Invoke-Py -m pip install --no-deps -e $Root

Write-Host ""
Invoke-Py -m lmkit.hardware

$channelForCheck = $Torch
& $script:VenvPython -c @"
import shutil, sys
import torch
channel = '$channelForCheck'
print('torch', torch.__version__)
print('cuda_available', torch.cuda.is_available())
if torch.cuda.is_available():
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    print('gpu', name)
    print('capability', '%s.%s' % (major, minor))
    print('recommended_precision', 'fp16' if major < 8 else 'bf16')
    if '2080' in name:
        print('This is an RTX 2080-class GPU. Train and chat with --profile rtx_2080_super.')
elif channel != 'cpu' and shutil.which('nvidia-smi'):
    print('nvidia-smi is available but this PyTorch build cannot see a GPU.', file=sys.stderr)
    print('Re-run: .\\setup.ps1 -ForceTorch -Torch cu124', file=sys.stderr)
    raise SystemExit(2)
"@
if ($LASTEXITCODE -ne 0) {
    throw "PyTorch does not see the NVIDIA GPU. See the message above."
}

Write-Host ""
Write-Host "Setup complete."
if (-not $SkipVenv) {
    Write-Host "Activate it with: .\.venv\Scripts\Activate.ps1"
    Write-Host "If that is blocked: Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass"
}
Write-Host "Then, for example:"
Write-Host "  python -m from_scratch.train --preset tiny --data .\examples\tiny_corpus.txt --output .\runs\tiny --steps 200 --profile rtx_2080_super"
