# CUDA Project — In-Place 2D Matrix Convolution (DPP, Lab 2)

GPU-accelerated **in-place 2D matrix convolution** in CUDA C++ targeting **Laboratory 2 (max grade = 10)** for Parallel and Distributed Programming (UBB).

## Key Highlights
- **Strictly In-Place (No 2nd $O(N \times M)$ Matrix):** Uses a race-free **2-Phase 2D-Tiled Delayed-Border** architecture — interior tile pixels are written directly in-place to `d_F` after `__syncthreads()`, while only the $r$-thick inter-block seams are buffered in `d_hBuf` and row-compacted `d_vBuf` and committed in Phase 2 (**up to 8.27× less auxiliary VRAM** than out-of-place).
- **Two CUDA Variants + CPU Baseline:**
  1. `sequential` — CPU in-place rolling ring buffer ($O(k \cdot M)$ auxiliary RAM).
  2. `global` — CUDA 2D-Tiled Delayed-Border In-Place (Global Memory + `__syncthreads()` intra-block race guard).
  3. `shared` — CUDA 2D-Tiled Delayed-Border In-Place (`__shared__` tile caching + `__constant__` convolution kernel).
- **Dual-GPU Fatbinary:** Compiles natively for both **GTX 1650 (`sm_75`)** and **RTX 4060 (`sm_89`)** plus forward-compatible PTX (`compute_89`) with zero code changes.
- **Verified:** **420 / 420** external runs across all 6 test cases (`TC1–TC6`) passed byte-for-byte verification against `output_seq.txt` (peak **153.93×** kernel speedup / **21.96×** total speedup including PCIe transfers on GTX 1650 for `10000×10000`, `k=5`).

## Quick Start (Windows — GTX 1650 / RTX 4060)

**Prerequisites:** NVIDIA CUDA Toolkit (`nvcc`) and Visual Studio 2022 C++ Build Tools (`cl.exe`).

```powershell
# 1. Compile portable fatbinary (auto-detects nvcc & MSVC)
.\build.ps1

# 2. Run interactive live demonstration menu
.\demo.ps1

# 3. Run full 10x external benchmark suite (TC1–TC6) & auto-save GPU-tagged CSVs
.\run_benchmark.ps1
```

Running `.\run_benchmark.ps1` on a teammate's **RTX 4060** automatically creates `results_summary_NVIDIA_GeForce_RTX_4060.csv` and `results_runs_NVIDIA_GeForce_RTX_4060.csv` without overwriting the GTX 1650 results.

## Repository Contents
| File | Description |
| :--- | :--- |
| `main.cu` | Full CPU sequential + CUDA Global + CUDA Shared+Constant in-place implementation |
| `build.ps1` | Auto-detecting fatbinary build script (`sm_75` + `sm_89` + PTX) |
| `generateMatrices.ps1` | Deterministic C#-buffered random matrix/kernel generator |
| `run_benchmark.ps1` | Automated 10× external benchmark & per-run verification harness |
| `demo.ps1` | Interactive lab presentation menu |
| `Documentation_CUDA.md` / `.txt` | Complete project report, proofs, benchmark tables, and oral defense Q&A |
| `results_*_GTX_1650.csv` | Raw (420 runs) and summarized benchmark results on NVIDIA GeForce GTX 1650 |
