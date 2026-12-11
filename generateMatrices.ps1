<#
.SYNOPSIS
    Fast deterministic matrix and convolution kernel generator for the CUDA project.
    Uses compiled C# buffered I/O so even 10,000 x 10,000 (100M ints) generates in ~2 seconds.
#>
param(
    [int]$n = 1000,
    [int]$m = 1000,
    [int]$k = 3,
    [int]$maxVal = 100,
    [int]$seed = 42,
    [string]$matrixFile = "MatrixF.txt",
    [string]$kernelFile = "ConvolutionM.txt"
)

$ErrorActionPreference = "Stop"

if ($k -le 0 -or ($k % 2) -eq 0) {
    throw "Kernel dimension k must be a positive odd integer (got $k)."
}

$csharpCode = @"
using System;
using System.IO;
using System.Text;

public static class FastMatrixGen {
    public static void WriteRandomMatrix(string path, int rows, int cols, string header, int maxExclusive, int seed) {
        var rng = new Random(seed);
        using (var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, 4 * 1024 * 1024))
        using (var sw = new StreamWriter(fs, new UTF8Encoding(false), 4 * 1024 * 1024)) {
            sw.WriteLine(header);
            var sb = new StringBuilder(cols * 4 + 16);
            for (int i = 0; i < rows; i++) {
                sb.Clear();
                for (int j = 0; j < cols; j++) {
                    if (j > 0) sb.Append(' ');
                    sb.Append(rng.Next(0, maxExclusive));
                }
                sw.WriteLine(sb.ToString());
            }
        }
    }
}
"@

if (-not ("FastMatrixGen" -as [type])) {
    Add-Type -TypeDefinition $csharpCode -Language CSharp
}

$matPath  = Join-Path (Get-Location) $matrixFile
$kernPath = Join-Path (Get-Location) $kernelFile

Write-Host "Generating $matrixFile ($n x $m) and $kernelFile ($k x $k) [seed=$seed]..." -ForegroundColor Cyan
[FastMatrixGen]::WriteRandomMatrix($matPath, $n, $m, "$n $m", $maxVal, $seed)
[FastMatrixGen]::WriteRandomMatrix($kernPath, $k, $k, "$k", 10, $seed + 1337)
Write-Host "Generated successfully!" -ForegroundColor Green
