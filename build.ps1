<#
.SYNOPSIS
    Portable build script for the DPP CUDA In-Place 2D Convolution project.
    Auto-detects CUDA Toolkit (nvcc) and Visual Studio C++ Build Tools (cl.exe),
    and compiles a fatbinary supporting both GTX 1650 (sm_75) and RTX 4060 (sm_89).
#>
param(
    [string]$Source = "main.cu",
    [string]$Output = "CudaConv.exe"
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $scriptDir

try {
    # 1. Locate nvcc.exe (PATH first, then system CUDA Toolkit dir, then user-local CUDA dir)
    $nvccCmd = Get-Command nvcc -ErrorAction SilentlyContinue
    if ($nvccCmd) {
        $nvcc = $nvccCmd.Source
    } else {
        $searchRoots = @(
            "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\bin\nvcc.exe",
            "$env:LOCALAPPDATA\CUDA\v*\bin\nvcc.exe"
        )
        $candidates = foreach ($pattern in $searchRoots) {
            Get-ChildItem -Path $pattern -ErrorAction SilentlyContinue
        }
        $candidates = $candidates | Sort-Object FullName -Descending
        if (-not $candidates) {
            throw "nvcc.exe not found! Install NVIDIA CUDA Toolkit first."
        }
        $nvcc = $candidates[0].FullName
    }
    $cudaBin = Split-Path -Parent $nvcc
    $cudaRoot = Split-Path -Parent $cudaBin
    $env:CUDA_PATH = $cudaRoot
    $env:PATH = "$cudaBin;$env:PATH"
    Write-Host "[Build] Using nvcc: $nvcc" -ForegroundColor Cyan

    # 2. Locate Visual Studio vcvars64.bat (auto-detect via vswhere or standard paths)
    $vcvars = $null
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vsPaths = & $vswhere -all -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        foreach ($p in $vsPaths) {
            $cand = Join-Path $p "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $cand) { $vcvars = $cand; break }
        }
    }
    if (-not $vcvars) {
        $fallbackPaths = @(
            "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
            "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
            "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
            "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
        )
        foreach ($cand in $fallbackPaths) {
            if (Test-Path $cand) { $vcvars = $cand; break }
        }
    }
    if (-not $vcvars) {
        throw "Visual Studio C++ Build Tools (vcvars64.bat) not found! Install VS 2022 Build Tools with C++ workload."
    }
    Write-Host "[Build] Using MSVC environment: $vcvars" -ForegroundColor Cyan

    # 3. Compile portable fatbinary:
    #    - sm_75: NVIDIA GeForce GTX 1650 (Turing)
    #    - sm_89: NVIDIA GeForce RTX 4060 (Ada Lovelace)
    #    - compute_89 PTX: Forward-compatible JIT for newer NVIDIA GPUs
    $nvccFlags = @(
        "-O3",
        "-std=c++17",
        "-Xcompiler", "`"/O2 /EHsc /W3`"",
        "-gencode", "arch=compute_75,code=sm_75",
        "-gencode", "arch=compute_89,code=sm_89",
        "-gencode", "arch=compute_89,code=compute_89",
        "`"$Source`"",
        "-o", "`"$Output`""
    ) -join " "

    Write-Host "[Build] Compiling $Source -> $Output (fatbinary: sm_75 + sm_89 + PTX)..." -ForegroundColor Yellow
    $cmdLine = "call `"$vcvars`" >nul && `"$nvcc`" $nvccFlags"
    cmd /c $cmdLine
    if ($LASTEXITCODE -ne 0) {
        throw "nvcc compilation failed with exit code $LASTEXITCODE"
    }

    Write-Host "[Build] Success! Created $Output" -ForegroundColor Green
    & ".\$Output" info
}
finally {
    Pop-Location
}
