<#
.SYNOPSIS
    Interactive Live Demonstration Menu for DPP CUDA Project (Laboratory 2 - In-Place 2D Convolution).
#>
$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $scriptDir

try {
    $exe = Join-Path $scriptDir "CudaConv.exe"
    if (-not (Test-Path $exe)) {
        & (Join-Path $scriptDir "build.ps1")
    }

    function Show-Header {
        Clear-Host
        Write-Host "========================================================================" -ForegroundColor Cyan
        Write-Host "  DPP CUDA Project (Lab 2: In-Place 2D Convolution) - Live Demo Menu    " -ForegroundColor White
        Write-Host "========================================================================" -ForegroundColor Cyan
    }

    function Run-DemoCase([int]$n, [int]$m, [int]$k, [int]$block) {
        Write-Host "`n[1/2] Generating MatrixF.txt ($n x $m) and ConvolutionM.txt ($k x $k)..." -ForegroundColor Yellow
        & (Join-Path $scriptDir "generateMatrices.ps1") -n $n -m $m -k $k

        Write-Host "`n[2/2] Running CPU Sequential + CUDA Global + CUDA Shared+Constant (block ${block}x${block})..." -ForegroundColor Green
        & $exe all $block "MatrixF.txt" "ConvolutionM.txt"

        if ($n -le 10 -and $m -le 10) {
            Write-Host "`n--- Input MatrixF.txt ($n x $m) ---" -ForegroundColor Yellow
            Get-Content "MatrixF.txt"
            Write-Host "`n--- Kernel ConvolutionM.txt ($k x $k) ---" -ForegroundColor Yellow
            Get-Content "ConvolutionM.txt"
            Write-Host "`n--- Resulting Output Matrix output.txt ($n x $m) ---" -ForegroundColor Yellow
            Get-Content "output.txt"
        }
    }

    function Run-Custom {
        Show-Header
        Write-Host "--- CUSTOM TEST CONFIGURATION ---`n" -ForegroundColor White
        $nIn = Read-Host "Rows N [default 1000]"
        $mIn = Read-Host "Cols M [default 1000]"
        $kIn = Read-Host "Odd Kernel size k (3, 5, ...) [default 3]"
        $bIn = Read-Host "CUDA Block size (8, 16, 32) [default 16]"

        $n = if ([string]::IsNullOrWhiteSpace($nIn)) { 1000 } else { [int]$nIn }
        $m = if ([string]::IsNullOrWhiteSpace($mIn)) { 1000 } else { [int]$mIn }
        $k = if ([string]::IsNullOrWhiteSpace($kIn)) { 3 }    else { [int]$kIn }
        $b = if ([string]::IsNullOrWhiteSpace($bIn)) { 16 }   else { [int]$bIn }

        Run-DemoCase $n $m $k $b
    }

    while ($true) {
        Show-Header
        Write-Host "Select an option to demonstrate:" -ForegroundColor White
        Write-Host "  [1] Quick Visual Demo:  5 x 5     (k=3, block=16x16) - prints matrices"
        Write-Host "  [2] Custom Input:       Enter your own N, M, k, blockSize"
        Write-Host "  [3] Official TC1:       10 x 10        (k=3, block=16x16)"
        Write-Host "  [4] Official TC2:       1000 x 1000    (k=3, block=16x16)"
        Write-Host "  [5] Official TC3:       10000 x 10000  (k=3, block=16x16)"
        Write-Host "  [6] Official TC4:       10 x 10000     (k=5, block=16x16)"
        Write-Host "  [7] Official TC5:       10000 x 10     (k=5, block=16x16)"
        Write-Host "  [8] Official TC6:       10000 x 10000  (k=5, block=16x16)"
        Write-Host "  [9] Show Detected GPU Info"
        Write-Host "  [0] Exit"
        Write-Host "========================================================================" -ForegroundColor Cyan

        $choice = Read-Host "Enter choice (0-9)"
        switch ($choice) {
            "1" { Run-DemoCase 5 5 3 16; pause }
            "2" { Run-Custom; pause }
            "3" { Run-DemoCase 10 10 3 16; pause }
            "4" { Run-DemoCase 1000 1000 3 16; pause }
            "5" { Run-DemoCase 10000 10000 3 16; pause }
            "6" { Run-DemoCase 10 10000 5 16; pause }
            "7" { Run-DemoCase 10000 10 5 16; pause }
            "8" { Run-DemoCase 10000 10000 5 16; pause }
            "9" { & $exe info; pause }
            "0" { return }
            default { Write-Host "Invalid choice!" -ForegroundColor Red; Start-Sleep 1 }
        }
    }
}
finally {
    Pop-Location
}
