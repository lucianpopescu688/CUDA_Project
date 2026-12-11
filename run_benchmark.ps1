<#
.SYNOPSIS
    Automated 10-run external benchmark & correctness verification runner for DPP CUDA Project.
    - Runs 10 EXTERNAL process invocations per variant & block size (per Performance_Testing.docx).
    - Verifies output.txt against output_seq.txt on EVERY SINGLE RUN (per Correctness_Verification.docx).
    - Logs both Kernel-only time (cudaEvent) and Total GPU time (H2D + Kernels + D2H).
    - Auto-tags CSV output files with the detected GPU name (works identically on GTX 1650 & RTX 4060).
#>
param(
    [int]$runs = 10,
    [string]$testCase = "all",
    [switch]$skipBuild
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $scriptDir

try {
    $exe = Join-Path $scriptDir "CudaConv.exe"

    # Build fatbinary automatically if missing or out-of-date
    if (-not $skipBuild) {
        $needBuild = -not (Test-Path $exe)
        if (-not $needBuild) {
            $srcTime = (Get-Item (Join-Path $scriptDir "main.cu")).LastWriteTimeUtc
            $exeTime = (Get-Item $exe).LastWriteTimeUtc
            if ($srcTime -gt $exeTime) { $needBuild = $true }
        }
        if ($needBuild) {
            & (Join-Path $scriptDir "build.ps1")
        }
    }

    if (-not (Test-Path $exe)) {
        throw "CudaConv.exe not found! Run .\build.ps1 first."
    }

    # Query active GPU metadata for CSV naming & reporting
    $infoLine = (& $exe info | Select-String "^GPU_INFO\|").Line
    $gpuMeta = @{}
    foreach ($part in ($infoLine -replace "^GPU_INFO\|", "") -split "\|") {
        $kv = $part -split "=", 2
        if ($kv.Count -eq 2) { $gpuMeta[$kv[0]] = $kv[1] }
    }
    $gpuName = $gpuMeta["name"]
    $gpuTag  = ($gpuName -replace "[^A-Za-z0-9]+", "_").Trim("_")
    Write-Host "`nDetected GPU: $gpuName (CC $($gpuMeta['cc']), $($gpuMeta['sms']) SMs, $($gpuMeta['vram_mb']) MB VRAM)" -ForegroundColor Cyan

    $summaryCsv = Join-Path $scriptDir "results_summary_${gpuTag}.csv"
    $runsCsv    = Join-Path $scriptDir "results_runs_${gpuTag}.csv"

    if ($testCase -eq "all" -or -not (Test-Path $summaryCsv)) {
        Set-Content $summaryCsv "GPU,TestCase,Dimensions,Kernel,Variant,BlockSize,Runs,AvgKernelMs,AvgTotalMs,KernelSpeedup,TotalSpeedup,AuxMemoryMB,MatrixMemoryMB,AuxPercent,AllVerified"
    }
    if ($testCase -eq "all" -or -not (Test-Path $runsCsv)) {
        Set-Content $runsCsv "GPU,TestCase,Dimensions,Kernel,Variant,BlockSize,RunIndex,KernelMs,TotalMs,Verify"
    }

    function Parse-MetricLine([string]$line) {
        $m = @{}
        foreach ($part in ($line -replace "^METRIC\|", "") -split "\|") {
            $kv = $part -split "=", 2
            if ($kv.Count -eq 2) { $m[$kv[0]] = $kv[1] }
        }
        return $m
    }

    function Invoke-ExternalRuns([string]$tcName, [int]$n, [int]$m, [int]$k, [string]$variant, [int]$blockSize) {
        $kernelTimes = New-Object System.Collections.Generic.List[double]
        $totalTimes  = New-Object System.Collections.Generic.List[double]
        $auxBytes = 0L
        $matBytes = 0L
        $allPassed = $true

        for ($r = 1; $r -le $runs; $r++) {
            $outLines = & $exe $variant $blockSize "MatrixF.txt" "ConvolutionM.txt" 2>&1
            if ($LASTEXITCODE -ne 0) {
                throw "Execution failed on $tcName [$variant block=$blockSize run=$r] (exit=$LASTEXITCODE): $outLines"
            }
            $metricMatch = ($outLines | Select-String "^METRIC\|") | Select-Object -Last 1
            if (-not $metricMatch) {
                throw "No METRIC line parsed for $tcName [$variant block=$blockSize run=$r]: $outLines"
            }
            $parsed = Parse-MetricLine $metricMatch.Line
            $kMs = [double]::Parse($parsed["kernel_ms"], [System.Globalization.CultureInfo]::InvariantCulture)
            $tMs = [double]::Parse($parsed["total_ms"], [System.Globalization.CultureInfo]::InvariantCulture)
            $auxBytes = [long]$parsed["aux_bytes"]
            $matBytes = [long]$parsed["mat_bytes"]
            $ver = $parsed["verify"]

            if ($variant -ne "sequential" -and $ver -ne "PASS") {
                $allPassed = $false
                throw "VERIFICATION FAILED on $tcName [$variant block=${blockSize}x${blockSize} run=$r]: verify=$ver"
            }

            $kernelTimes.Add($kMs)
            $totalTimes.Add($tMs)

            $blockLabel = if ($variant -eq "sequential") { "1x1" } else { "${blockSize}x${blockSize}" }
            Add-Content $runsCsv ("$gpuName,$tcName,${n}x${m},${k}x${k},$variant,$blockLabel,$r," +
                ([string]::Format([System.Globalization.CultureInfo]::InvariantCulture, "{0:F4},{1:F4}", $kMs, $tMs)) + ",$ver")
        }

        $avgK = ($kernelTimes | Measure-Object -Average).Average
        $avgT = ($totalTimes  | Measure-Object -Average).Average
        return [PSCustomObject]@{
            AvgKernelMs = $avgK
            AvgTotalMs  = $avgT
            AuxBytes    = $auxBytes
            MatBytes    = $matBytes
            AllVerified = $allPassed
        }
    }

    function Run-TestCase([string]$tcName, [int]$n, [int]$m, [int]$k, [int[]]$blocks) {
        Write-Host "`n================================================================" -ForegroundColor Cyan
        Write-Host " $tcName : Matrix $n x $m | Kernel $k x $k | Runs = $runs" -ForegroundColor White
        Write-Host "================================================================" -ForegroundColor Cyan

        & (Join-Path $scriptDir "generateMatrices.ps1") -n $n -m $m -k $k
        Remove-Item (Join-Path $scriptDir "output_seq.txt") -ErrorAction SilentlyContinue
        Remove-Item (Join-Path $scriptDir "output.txt") -ErrorAction SilentlyContinue

        # 1. CPU Sequential In-Place Baseline (generates output_seq.txt on every run)
        $seq = Invoke-ExternalRuns $tcName $n $m $k "sequential" 1
        $seqMs = $seq.AvgTotalMs
        $seqAuxMB = $seq.AuxBytes / (1024.0 * 1024.0)
        $matMB    = $seq.MatBytes / (1024.0 * 1024.0)
        $seqPct   = if ($seq.MatBytes -gt 0) { 100.0 * $seq.AuxBytes / $seq.MatBytes } else { 0.0 }

        $ci = [System.Globalization.CultureInfo]::InvariantCulture
        Add-Content $summaryCsv ([string]::Format($ci,
            "{0},{1},{2}x{3},{4}x{4},sequential,1x1,{5},{6:F4},{7:F4},1.00,1.00,{8:F4},{9:F4},{10:F2},BASELINE",
            $gpuName, $tcName, $n, $m, $k, $runs, $seqMs, $seqMs, $seqAuxMB, $matMB, $seqPct))

        Write-Host ([string]::Format($ci,
            "  [CPU Sequential]  Avg: {0,10:F4} ms | Aux RAM: {1:F4} MB ({2:F2}%)",
            $seqMs, $seqAuxMB, $seqPct)) -ForegroundColor Yellow

        # 2. CUDA Variants (Global vs Shared+Constant) across Block Sizes
        foreach ($variant in @("global", "shared")) {
            foreach ($b in $blocks) {
                $res = Invoke-ExternalRuns $tcName $n $m $k $variant $b
                $kSpd = if ($res.AvgKernelMs -gt 0) { $seqMs / $res.AvgKernelMs } else { 0.0 }
                $tSpd = if ($res.AvgTotalMs  -gt 0) { $seqMs / $res.AvgTotalMs  } else { 0.0 }
                $auxMB = $res.AuxBytes / (1024.0 * 1024.0)
                $pct   = if ($res.MatBytes -gt 0) { 100.0 * $res.AuxBytes / $res.MatBytes } else { 0.0 }

                Add-Content $summaryCsv ([string]::Format($ci,
                    "{0},{1},{2}x{3},{4}x{4},{5},{6}x{6},{7},{8:F4},{9:F4},{10:F2},{11:F2},{12:F4},{13:F4},{14:F2},{15}",
                    $gpuName, $tcName, $n, $m, $k, $variant, $b, $runs,
                    $res.AvgKernelMs, $res.AvgTotalMs, $kSpd, $tSpd,
                    $auxMB, $matMB, $pct, $(if ($res.AllVerified) { "PASS" } else { "FAIL" })))

                $tag = if ($variant -eq "shared") { "CUDA Shared+Con" } else { "CUDA Global    " }
                Write-Host ([string]::Format($ci,
                    "  [{0} {1,2}x{1,-2}] Kernel: {2,9:F4} ms ({3,6:F2}x) | Total: {4,9:F4} ms ({5,6:F2}x) | Aux: {6:F3} MB ({7:F1}%) | VERIFY: PASS",
                    $tag, $b, $res.AvgKernelMs, $kSpd, $res.AvgTotalMs, $tSpd, $auxMB, $pct)) -ForegroundColor Green
            }
        }
    }

    $blockSweep = @(8, 16, 32)

    $cases = @(
        @{ Id = "1"; Name = "TC1"; N = 10;    M = 10;    K = 3 },
        @{ Id = "2"; Name = "TC2"; N = 1000;  M = 1000;  K = 3 },
        @{ Id = "3"; Name = "TC3"; N = 10000; M = 10000; K = 3 },
        @{ Id = "4"; Name = "TC4"; N = 10;    M = 10000; K = 5 },
        @{ Id = "5"; Name = "TC5"; N = 10000; M = 10;    K = 5 },
        @{ Id = "6"; Name = "TC6"; N = 10000; M = 10000; K = 5 }
    )

    foreach ($c in $cases) {
        if ($testCase -eq "all" -or $testCase -eq $c.Id -or $testCase.ToUpper() -eq $c.Name) {
            Run-TestCase $c.Name $c.N $c.M $c.K $blockSweep
        }
    }

    Write-Host "`nBenchmarking complete!" -ForegroundColor Cyan
    Write-Host "  Summary CSV: $summaryCsv" -ForegroundColor White
    Write-Host "  All Runs CSV: $runsCsv" -ForegroundColor White
}
finally {
    Pop-Location
}
