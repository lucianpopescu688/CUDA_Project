# Parallel and Distributed Programming (DPP) — CUDA Project Documentation

**Topic:** Laboratory 2 — In-Place 2D Matrix Convolution in CUDA (Maximum Grade = 10)  
**Target GPUs:** Portable Fatbinary — NVIDIA GeForce GTX 1650 (`sm_75`, Turing) & NVIDIA GeForce RTX 4060 (`sm_89`, Ada Lovelace) + forward-compatible PTX (`compute_89`)  
**Source File:** `main.cu`  
**Automation Scripts:** `build.ps1`, `generateMatrices.ps1`, `run_benchmark.ps1`, `demo.ps1`

---

## 1. Requirements Analysis

### 1.1 Problem Formulation
Given an input matrix $F$ of dimensions $N \times M$ (read from `MatrixF.txt`) and an odd-sized convolution kernel $C$ of dimensions $k \times k$ (read from `ConvolutionM.txt`, where $r = \lfloor k/2 \rfloor$), compute the 2D spatial convolution directly **in-place** inside $F$'s memory:

$$F'[i, j] = \sum_{a = -r}^{r} \sum_{b = -r}^{r} F_{\text{clamped}}(i + a, j + b) \cdot C[a + r, b + r], \quad 0 \le i < N,\; 0 \le j < M$$

where out-of-bounds indices use **clamped virtual borders** (replicated boundary elements, matching the official DPP Lab 1/2 specification):

$$F_{\text{clamped}}(r', c') = F\big[\max(0, \min(N - 1, r')),\; \max(0, \min(M - 1, c'))\big]$$

### 1.2 Constraints & Course Compliance
- **In-Place Memory Constraint (Lab 2 — Grade 10):** Neither the host nor the GPU allocates a second full $O(N \times M)$ output matrix ($V$). The original matrix buffer (`h_F` on host, `d_F` on device) is overwritten in-place.
- **CUDA-Oriented Parallelization (`CUDA_Project.docx`):** Instead of CPU-style coarse $p$-thread horizontal/vertical slices, the computation launches a massive 2D grid of CUDA threads (1 thread per matrix element, up to $10^8$ threads on $10000 \times 10000$).
- **Sequential Baseline (`Performance_Testing.docx`):** A CPU sequential in-place baseline (`O(k·M)` auxiliary RAM) is implemented in the same binary and compiled with full MSVC `/O2` optimization.
- **External 10-Run Measurement (`Performance_Testing.docx`):** Every configuration is executed **10 times externally** as separate OS processes via `run_benchmark.ps1` (no internal measurement loop). File I/O is excluded from compute timing; both **Kernel-Only time (`cudaEvent`)** and **Total GPU time (`H2D + Kernels + D2H`)** are recorded.
- **Per-Run Correctness Verification (`Correctness_Verification.docx`):** Every single one of the 10 external executions loads from the same `MatrixF.txt` & `ConvolutionM.txt`, writes `output.txt`, and verifies byte-for-byte equality against `output_seq.txt`.

---

## 2. Architecture & Design

### 2.1 Data Representation
- **Flat 1D Row-Major Storage:** Both $F(N \times M)$ and $C(k \times k)$ are stored as contiguous 1D `int` arrays (`F[row * M + col]`), ensuring coalesced global memory transactions on the GPU (adjacent threads in a warp access consecutive 4-byte addresses) and eliminating `int**` pointer indirection.
- **Host & Device Memory Ownership:**
  - Host holds a single `std::vector<int> F(N * M)` (381.47 MB for $10000 \times 10000$). After GPU execution, `cudaMemcpy(..., cudaMemcpyDeviceToHost)` writes the result directly back into `F`.
  - GPU holds a single `int* d_F` of size $N \times M$, plus compact auxiliary seam buffers (`d_hBuf`, `d_vBuf`) strictly smaller than $N \times M$.

### 2.2 CPU Sequential In-Place Algorithm — Strictly $O(k \cdot M)$ Auxiliary Space
Writing row $i$ directly back to `F[i]` would corrupt original values still needed by rows $i+1 \dots i+r$. `sequential_in_place` resolves this with a **rolling ring buffer** of $(r + 1)$ rows plus 1 output row (`out_row`):
- Before computing row $i$, original `F[i]` is copied into `ring[i % (r + 1)]`.
- For any vertical offset $a \in [-r, r]$ with clamped row `src_r = clamp(i + a, 0, N - 1)`:
  - If `src_r <= i`, the original row resides intact in `ring[src_r % (r + 1)]`.
  - If `src_r > i`, the original row is still untouched in `F[src_r]`.
- Auxiliary RAM is $(r + 2) \cdot M \cdot 4$ bytes: only **117 KB** ($k=3$) or **156 KB** ($k=5$) on a $10000 \times 10000$ (381.5 MB) matrix (**0.03–0.04%** of matrix size).

### 2.3 CUDA In-Place Algorithm: 2D-Tiled Delayed-Border Partitioning
Directly overwriting `d_F` across asynchronous thread blocks creates **Write-After-Read (WAR)** hazards at two levels:
1. **Intra-block WAR hazard:** Warps inside the same thread block execute independently; one warp could overwrite a pixel before a neighboring warp in the same block reads it.
2. **Inter-block WAR hazard:** CUDA provides no lightweight grid-wide synchronization without occupancy penalties; Block `(bx, by)` could overwrite its border pixels while neighboring Block `(bx±1, by±1)` is still reading them.

Our **2-Phase Delayed-Border Architecture** mirrors Lab 2's barrier + delayed boundary write strategy cleanly on GPU:

```mermaid
flowchart TD
    A["Host: Read MatrixF.txt & ConvolutionM.txt"] --> B["H2D Copy: h_F -> d_F (single N×M buffer)"]
    B --> C["Phase 1 Kernel: 2D Grid (ceil(M/B) × ceil(N/B)), Block (B × B)"]
    C --> D["Read k×k neighborhood<br/>(Global Memory OR Cooperative Shared Tile + Constant C)"]
    D --> E["__syncthreads() Intra-Block Barrier<br/>(all warps finish reading before any write)"]
    E --> F{"Cell location in tile?"}
    F -- "Strictly Interior<br/>(or outer matrix edge)" --> G["Write DIRECTLY IN-PLACE to d_F"]
    F -- "Horizontal Inter-Block Seam<br/>(within r of top/bottom block edge)" --> H["Buffer into d_hBuf<br/>((gridY-1) × 2r × M)"]
    F -- "Vertical Inter-Block Seam<br/>(strictly non-HSeam rows)" --> I["Buffer into compacted d_vBuf<br/>(vRows × (gridX-1) × 2r)"]
    G --> J["Implicit Grid-Wide Barrier (Kernel Boundary)"]
    H --> J
    I --> J
    J --> K["Phase 2 Kernels: commit_h_seams & commit_v_seams<br/>Copy buffered seams into d_F (disjoint coordinates)"]
    K --> L["D2H Copy: d_F -> h_F (overwrites host array in-place)"]
```

#### Mathematical Proof of Race-Freedom & Zero Overlap
For block dimensions $B \times B$ (with $B \ge 2r$, satisfied for all $B \in \{8, 16, 32\}$ and $k \in \{3, 5\}$):
- Every matrix element $(row, col)$ belongs to **exactly one** of 3 pairwise-disjoint sets:
  1. **Horizontal seam** (`onHSeam`): within $r$ rows of a horizontal block boundary (`blockIdx.y > 0 && ty < r` or `blockIdx.y < gridY - 1 && ty >= B - r`). Stored in `d_hBuf` (size $(gridY - 1) \cdot 2r \cdot M$). Seam-intersection corners are handled here once.
  2. **Vertical seam** (`!onHSeam && onVSeam`): within $r$ columns of a vertical block boundary, excluding horizontal seam rows. Stored in **row-compacted** `d_vBuf` (`vRows` excludes all H-seam rows so **zero bytes are wasted on corners**).
  3. **Strictly interior** (`!onHSeam && !onVSeam`): never read by any other thread block. Written directly into `d_F` after `__syncthreads()`.
- Because Phase 1 never mutates any pixel read by another block, and `__syncthreads()` guarantees all intra-block reads complete before any intra-block write, Phase 1 is **100% race-free**.
- Phase 2 executes after Phase 1 completes across the entire GPU (implicit stream barrier), writing `d_hBuf` and `d_vBuf` to disjoint coordinates in `d_F`.

#### Auxiliary VRAM Formula
For a large square $N \times N$ matrix with block size $B \times B$ and radius $r = \lfloor k/2 \rfloor$, the fraction of pixels buffered in auxiliary VRAM is:

$$\text{Aux Ratio} \approx 1 - \left(1 - \frac{2r}{B}\right)^2 = \frac{4r}{B} - \frac{4r^2}{B^2}$$

| Block Size | $k = 3$ ($r=1$) Aux VRAM % | Memory Savings vs Out-of-Place | $k = 5$ ($r=2$) Aux VRAM % | Memory Savings vs Out-of-Place |
| :---: | :---: | :---: | :---: | :---: |
| `8 × 8` | 43.7% (166.8 MB) | **2.29×** | 75.0% (286.0 MB) | **1.33×** |
| `16 × 16` | 23.4% (89.3 MB) | **4.27×** | 43.7% (166.7 MB) | **2.29×** |
| `32 × 32` | **12.1% (46.1 MB)** | **8.27×** | **23.4% (89.3 MB)** | **4.27×** |

### 2.4 Implemented CUDA Variants
1. **`global` (`conv_inplace_global_phase1`):**
   - Reads both `d_F` and `d_C` directly from global memory.
   - Calls `__syncthreads()` **even without using shared memory**, strictly to guard against intra-block warp WAR hazards before writing interior cells in-place!
   - Serves as an uncached GPU baseline illustrating memory-hierarchy bottlenecks.
2. **`shared` (`conv_inplace_shared_phase1`):**
   - Stores convolution kernel $C$ in **`__constant__` memory** (`d_C_const`), taking advantage of dedicated read-only constant cache with single-cycle warp broadcast.
   - Allocates dynamic **`__shared__` memory** of size $(B + 2r) \times (B + 2r)$ ints (only **5.1 KB** for $32 \times 32, k=5$, well under the 48 KB/block limit for high SM occupancy).
   - All threads in the block cooperatively load the tile + halo (with clamped virtual borders pre-applied) in a strided loop before `__syncthreads()`, so the inner $k \times k$ convolution loop is completely branchless and served from on-chip SRAM.

---

## 3. Implementation Details & Portability

- **Single-File Architecture (`main.cu`):** Designed to upload cleanly to MS Teams without archives (`Laboratory_Organization_Rules.docx`).
- **Dual-GPU Fatbinary Compilation (`build.ps1`):**
  ```powershell
  nvcc -O3 -std=c++17 -Xcompiler "/O2 /EHsc /W3" `
       -gencode arch=compute_75,code=sm_75 `
       -gencode arch=compute_89,code=sm_89 `
       -gencode arch=compute_89,code=compute_89 `
       main.cu -o CudaConv.exe
  ```
  The exact same source code, scripts, and compiled executable run natively on both **GTX 1650 (`sm_75`)** and **RTX 4060 (`sm_89`)** with zero code modifications.
- **Fast Buffered Plain-Text I/O:** Custom 16 MB buffered `fread` integer reader and two-digit lookup `fwrite` integer writer keep 100% standard plain-text file formats while accelerating $10000 \times 10000$ (~300–500 MB) I/O by >5×.
- **Timing Methodology:**
  - `cudaSetDevice(0); cudaFree(0);` initializes the CUDA driver context once at startup (excluded from compute timers).
  - `KernelMs` is measured strictly with `cudaEventElapsedTime` around Phase 1 + Phase 2 kernels.
  - `TotalMs` is measured with `cudaEventElapsedTime` around `H2D cudaMemcpy` + Phase 1/2 Kernels + `D2H cudaMemcpy`.

---

## 4. Test Environment & Test Cases

### 4.1 Hardware & Toolchain (Machine 1 — Verified)
- **CPU:** AMD Ryzen 7 3750H (4 Cores / 8 Logical Threads, 2.3–4.0 GHz), 32 GB RAM
- **GPU 1:** NVIDIA GeForce GTX 1650 (Turing, Compute Capability 7.5, 16 SMs, 4095 MB VRAM, 48 KB shared memory/block)
- **CUDA Toolkit:** Release 13.5 (`V13.5.79`), Host Compiler: Visual Studio 2022 MSVC `14.44.35207` (`/O2`)
- **GPU 2 (Teammate Slot):** NVIDIA GeForce RTX 4060 (Ada Lovelace, Compute Capability 8.9, 24 SMs, 8192 MB VRAM) — run `.\run_benchmark.ps1` on the RTX 4060 machine to populate `results_summary_NVIDIA_GeForce_RTX_4060.csv`.

### 4.2 Official Test Cases (420 Total External Runs Verified)
| Test Case | Matrix Size ($N \times M$) | Kernel ($k \times k$) | Elements | Matrix Size | Block Sweep | Runs/Config |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TC1** | `10 × 10` | `3 × 3` | 100 | 0.4 KB | `8×8`, `16×16`, `32×32` | 10 external |
| **TC2** | `1000 × 1000` | `3 × 3` | 1,000,000 | 3.81 MB | `8×8`, `16×16`, `32×32` | 10 external |
| **TC3** | `10000 × 10000` | `3 × 3` | 100,000,000 | 381.47 MB | `8×8`, `16×16`, `32×32` | 10 external |
| **TC4** | `10 × 10000` | `5 × 5` | 100,000 | 0.38 MB | `8×8`, `16×16`, `32×32` | 10 external |
| **TC5** | `10000 × 10` | `5 × 5` | 100,000 | 0.38 MB | `8×8`, `16×16`, `32×32` | 10 external |
| **TC6** | `10000 × 10000` | `5 × 5` | 100,000,000 | 381.47 MB | `8×8`, `16×16`, `32×32` | 10 external |

**Correctness Verification Result:** **420 / 420 runs (100%) PASSED** byte-for-byte comparison against `output_seq.txt` (plus 54 additional edge-case checks on non-multiple dimensions like `17×23`, `33×9`, `1×100`, `100×1`, and an independent brute-force Python reference verification).

---

## 5. Performance Results — NVIDIA GeForce GTX 1650 (Mean of 10 External Runs)

Full per-run raw logs are stored in `results_runs_NVIDIA_GeForce_GTX_1650.csv` and summary averages in `results_summary_NVIDIA_GeForce_GTX_1650.csv`. Speedup is calculated against the CPU Sequential In-Place baseline (`T_seq / T_gpu`). Bold rows denote the best configuration per test case.

### TC1: `10 × 10`, Kernel `3 × 3` (Micro Workload)
| Variant | Block | Avg Kernel (ms) | Kernel Speedup | Avg Total GPU (ms) | Total Speedup | Aux Mem | Verified |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CPU Sequential** | `1×1` | **0.0284** | **1.00×** | **0.0284** | **1.00×** | 0.12 KB | BASELINE |
| CUDA Global | `8×8` | 2.8524 | 0.01× | 3.2958 | 0.01× | 0.18 KB (45.0%) | 10/10 PASS |
| CUDA Global | `16×16` | 2.5595 | 0.01× | 3.1089 | 0.01× | 0.04 KB (9.0%) | 10/10 PASS |
| CUDA Global | `32×32` | 2.1956 | 0.01× | 2.5492 | 0.01× | 0.04 KB (9.0%) | 10/10 PASS |
| CUDA Shared+Const | `8×8` | 0.9177 | 0.03× | 3.0342 | 0.01× | 0.18 KB (45.0%) | 10/10 PASS |
| CUDA Shared+Const | `16×16` | 0.5322 | 0.05× | 2.7047 | 0.01× | 0.04 KB (9.0%) | 10/10 PASS |
| CUDA Shared+Const | `32×32` | 0.4975 | 0.06× | 2.6493 | 0.01× | 0.04 KB (9.0%) | 10/10 PASS |

### TC2: `1000 × 1000`, Kernel `3 × 3` (Medium Square — 1M Elements, 3.81 MB)
| Variant | Block | Avg Kernel (ms) | Kernel Speedup | Avg Total GPU (ms) | Total Speedup | Aux Mem | Verified |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CPU Sequential | `1×1` | 22.7227 | 1.00× | 22.7227 | 1.00× | 0.011 MB (0.3%) | BASELINE |
| CUDA Global | `8×8` | 2.9424 | 7.72× | 5.4650 | 4.16× | 1.658 MB (43.5%) | 10/10 PASS |
| CUDA Global | `16×16` | 2.8747 | 7.90× | 5.2653 | 4.32× | 0.887 MB (23.3%) | 10/10 PASS |
| CUDA Global | `32×32` | 2.6606 | 8.54× | **4.8645** | **4.67×** | **0.458 MB (12.0%)** | 10/10 PASS |
| **CUDA Shared+Const** | **`8×8`** | **1.0337** | **21.98×** | 4.9269 | 4.61× | 1.658 MB (43.5%) | 10/10 PASS |
| CUDA Shared+Const | `16×16` | 1.3219 | 17.19× | 5.3350 | 4.26× | 0.887 MB (23.3%) | 10/10 PASS |
| CUDA Shared+Const | `32×32` | 1.1219 | 20.25× | 5.1237 | 4.43× | **0.458 MB (12.0%)** | 10/10 PASS |

### TC3: `10000 × 10000`, Kernel `3 × 3` (Massive Square — 100M Elements, 381.47 MB)
| Variant | Block | Avg Kernel (ms) | Kernel Speedup | Avg Total GPU (ms) | Total Speedup | Aux Mem | Verified |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CPU Sequential | `1×1` | 2198.1108 | 1.00× | 2198.1108 | 1.00× | 0.114 MB (0.03%) | BASELINE |
| CUDA Global | `8×8` | 25.0837 | 87.63× | 196.7112 | 11.17× | 166.779 MB (43.7%) | 10/10 PASS |
| CUDA Global | `16×16` | 22.9515 | 95.77× | 194.1610 | 11.32× | 89.274 MB (23.4%) | 10/10 PASS |
| CUDA Global | `32×32` | 23.6111 | 93.10× | 195.5505 | 11.24× | **46.122 MB (12.1%)** | 10/10 PASS |
| CUDA Shared+Const | `8×8` | 23.8983 | 91.98× | 193.6094 | 11.35× | 166.779 MB (43.7%) | 10/10 PASS |
| **CUDA Shared+Const** | **`16×16`** | **22.6726** | **96.95×** | **187.8706** | **11.70×** | 89.274 MB (23.4%) | 10/10 PASS |
| CUDA Shared+Const | `32×32` | 23.8353 | 92.22× | 196.3392 | 11.20× | **46.122 MB (12.1%)** | 10/10 PASS |

### TC4: `10 × 10000`, Kernel `5 × 5` (Wide Rectangular — 100K Elements, 0.38 MB)
| Variant | Block | Avg Kernel (ms) | Kernel Speedup | Avg Total GPU (ms) | Total Speedup | Aux Mem | Verified |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CPU Sequential | `1×1` | 4.5838 | 1.00× | 4.5838 | 1.00× | 0.153 MB (40.0%) | BASELINE |
| CUDA Global | `8×8` | 2.7428 | 1.67× | 3.3725 | 1.36× | 0.267 MB (70.0%) | 10/10 PASS |
| CUDA Global | `16×16` | 2.4854 | 1.84× | **3.0927** | **1.48×** | 0.095 MB (25.0%) | 10/10 PASS |
| CUDA Global | `32×32` | 2.6218 | 1.75× | 3.3206 | 1.38× | **0.048 MB (12.5%)** | 10/10 PASS |
| CUDA Shared+Const | `8×8` | 1.1323 | 4.05× | 3.4731 | 1.32× | 0.267 MB (70.0%) | 10/10 PASS |
| **CUDA Shared+Const** | **`16×16`** | **0.7787** | **5.89×** | 3.1269 | 1.47× | 0.095 MB (25.0%) | 10/10 PASS |
| CUDA Shared+Const | `32×32` | 0.9651 | 4.75× | 3.5572 | 1.29× | **0.048 MB (12.5%)** | 10/10 PASS |

### TC5: `10000 × 10`, Kernel `5 × 5` (Tall Rectangular — 100K Elements, 0.38 MB)
| Variant | Block | Avg Kernel (ms) | Kernel Speedup | Avg Total GPU (ms) | Total Speedup | Aux Mem | Verified |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CPU Sequential | `1×1` | 6.7315 | 1.00× | 6.7315 | 1.00× | 0.0002 MB (0.04%) | BASELINE |
| CUDA Global | `8×8` | 2.6484 | 2.54× | **3.2230** | **2.09×** | 0.267 MB (70.0%) | 10/10 PASS |
| CUDA Global | `16×16` | 3.0849 | 2.18× | 3.8779 | 1.74× | 0.095 MB (25.0%) | 10/10 PASS |
| CUDA Global | `32×32` | 2.9508 | 2.28× | 3.6872 | 1.83× | **0.048 MB (12.5%)** | 10/10 PASS |
| CUDA Shared+Const | `8×8` | 1.0198 | 6.60× | 3.3909 | 1.99× | 0.267 MB (70.0%) | 10/10 PASS |
| **CUDA Shared+Const** | **`16×16`** | **0.8713** | **7.73×** | 3.2603 | 2.06× | 0.095 MB (25.0%) | 10/10 PASS |
| CUDA Shared+Const | `32×32` | 1.0874 | 6.19× | 3.5295 | 1.91× | **0.048 MB (12.5%)** | 10/10 PASS |

### TC6: `10000 × 10000`, Kernel `5 × 5` (Massive Square — 100M Elements, 381.47 MB)
| Variant | Block | Avg Kernel (ms) | Kernel Speedup | Avg Total GPU (ms) | Total Speedup | Aux Mem | Verified |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CPU Sequential | `1×1` | 4274.9922 | 1.00× | 4274.9922 | 1.00× | 0.153 MB (0.04%) | BASELINE |
| CUDA Global | `8×8` | 48.2208 | 88.65× | 213.0062 | 20.07× | 285.950 MB (75.0%) | 10/10 PASS |
| CUDA Global | `16×16` | 40.7370 | 104.94× | 203.5542 | 21.00× | 166.664 MB (43.7%) | 10/10 PASS |
| CUDA Global | `32×32` | 41.6349 | 102.68× | 207.5661 | 20.60× | **89.274 MB (23.4%)** | 10/10 PASS |
| CUDA Shared+Const | `8×8` | 29.7003 | 143.94× | **192.7809** | **22.18×** | 285.950 MB (75.0%) | 10/10 PASS |
| **CUDA Shared+Const** | **`16×16`** | **27.7731** | **153.93×** | 194.6533 | 21.96× | 166.664 MB (43.7%) | 10/10 PASS |
| CUDA Shared+Const | `32×32` | 29.1317 | 146.75× | 195.3643 | 21.88× | **89.274 MB (23.4%)** | 10/10 PASS |

---

## 6. Comparative Analysis & Cross-Laboratory Reference

### 6.1 Best Performing Variant per Test Case (GTX 1650)
| Test Case | Dimensions & Kernel | Best Overall Variant | Best Kernel Time | Kernel Speedup | Total GPU Time | Total Speedup |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **TC1** | `10 × 10` (`3×3`) | CPU Sequential In-Place | `0.0284 ms` | `1.00×` | `0.0284 ms` | `1.00×` |
| **TC2** | `1000 × 1000` (`3×3`) | CUDA Shared+Const `8×8` / `32×32` | `1.0337 ms` | **21.98×** | `4.9269 ms` | **4.61×** |
| **TC3** | `10000 × 10000` (`3×3`) | CUDA Shared+Const `16×16` | `22.6726 ms` | **96.95×** | `187.8706 ms` | **11.70×** |
| **TC4** | `10 × 10000` (`5×5`) | CUDA Shared+Const `16×16` | `0.7787 ms` | **5.89×** | `3.1269 ms` | **1.47×** |
| **TC5** | `10000 × 10` (`5×5`) | CUDA Shared+Const `16×16` | `0.8713 ms` | **7.73×** | `3.2603 ms` | **2.06×** |
| **TC6** | `10000 × 10000` (`5×5`) | CUDA Shared+Const `16×16` | **`27.7731 ms`** | **153.93×** | **`194.6533 ms`** | **21.96×** |

### 6.2 Key Performance Insights
1. **Why Shared+Constant Memory Dominates at $k = 5$ (and Medium/Thin Matrices):**
   - At `TC6 (10000×10000, k=5)`, Shared+Constant (`27.77 ms`) is **1.47× faster** than Global Memory (`40.74 ms`) and achieves **153.93×** kernel speedup over CPU Sequential!
   - With a `5×5` kernel, each pixel performs **25 MACs** (2.78× more work than `3×3`). Without shared memory, threads re-read overlapping neighbors up to 25 times from global/L1 memory, causing cache thrashing. With shared memory tiling, each tile + halo is loaded **once** into on-chip SRAM, and `d_C_const` broadcasts kernel weights in 1 cycle.
   - At `TC3 (10000×10000, k=3)`, arithmetic intensity is low (9 MACs/pixel), so both Global (`22.95 ms`) and Shared+Constant (`22.67 ms`) are bound by GDDR5/GDDR6 DRAM bandwidth (~128 GB/s theoretical; ~34 GB/s effective with Phase 1 + Phase 2 reads/writes). Notice how going from `k=3` to `k=5` nearly **doubles** CPU time (`2198 ms -> 4275 ms`), while Shared+Constant GPU time increases by only **22.5%** (`22.67 ms -> 27.77 ms`)!
2. **PCIe Transfer Bottleneck (`KernelMs` vs `TotalMs`):**
   - On `TC3` & `TC6`, copying 381.47 MB Host→Device and 381.47 MB Device→Host (763 MB round-trip over PCIe 3.0 from pageable host RAM) takes **~165 ms** (~4.6 GB/s effective).
   - Even *including* this PCIe overhead, CUDA still delivers **11.7×** (`k=3`) and **22.0×** (`k=5`) end-to-end speedup! In a real multi-pass image pipeline where frames remain resident in VRAM across filters, the effective speedup approaches the **97×–154×** kernel-only figure.
3. **Block Size Trade-Off (`8×8` vs `16×16` vs `32×32`):**
   - **`16×16` (256 threads/block)** achieves the fastest kernel execution on almost every large workload (`TC3–TC6`), striking the optimal balance between warp scheduling occupancy (multiple blocks per SM) and halo load overhead.
   - **`32×32` (1024 threads/block)** runs within 5% of `16×16` while slashing auxiliary seam VRAM in **half** (`12.1%` / 46.1 MB at `k=3`; `23.4%` / 89.3 MB at `k=5`), making it the most memory-efficient in-place choice.
   - **`8×8` (64 threads/block)** suffers from higher seam overhead (43.7–75.0% auxiliary VRAM) and lower per-block data reuse, though it still achieves high occupancy on smaller matrices (`TC2`).

### 6.3 Cross-Laboratory Comparison (Same Laptop: AMD Ryzen 7 3750H + GTX 1650)
Comparing against your previous Laboratory 1 & Laboratory 2 CPU-parallel results on the exact same machine:

| Workload | Lab 1 Java Parallel (Best) | Lab 1 / Lab 2 C++ CPU Parallel (Best) | CUDA GTX 1650 Total (H2D+K+D2H) | CUDA GTX 1650 Kernel-Only | GPU Kernel vs Best CPU Parallel |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`1000 × 1000` (`k=3`)** | `61.46 ms` (Lab 1, `p=4`) | `9.50 ms` (Lab 1 Block, `p=8`) | `4.93 ms` | **`1.03 ms`** | **9.2× faster** |
| **`10 × 10000` (`k=5`)** | `34.20 ms` (Lab 1, `p=16`) | `3.60 ms` (Lab 1 Static Block, `p=4`) | `3.13 ms` | **`0.78 ms`** | **4.6× faster** |
| **`10000 × 10` (`k=5`)** | `33.41 ms` (Lab 1, `p=8`) | `4.01 ms` (Lab 1 Dyn Horiz, `p=16`) | `3.26 ms` | **`0.87 ms`** | **4.6× faster** |
| **`10000 × 10000` (`k=3`)** | `682.30 ms` (Lab 2, `p=4`) | `36.80 ms`* (Lab 2, `p=4`) | `187.87 ms` | **`22.67 ms`** | **1.6× faster** (general `k×k`) |
| **`10000 × 10000` (`k=5`)** | `3073.55 ms` (Lab 1, `p=16`) | `1175.98 ms` (Lab 1 Static Block, `p=8`) | **`194.65 ms`** (**6.0× faster**) | **`27.77 ms`** | **42.3× faster** |

*\*Note: Lab 2's C++ `36.80 ms` result used a hardcoded 3×3 unrolled stencil with preserved outer borders, whereas our CUDA project supports arbitrary odd `k×k` kernels with full clamped virtual borders.*

---

## 7. Multi-GPU Portability Slot (GTX 1650 vs Teammate's RTX 4060)

No source code or script changes are needed to run on your teammate's **RTX 4060**. Simply copy the `CUDA Project` folder (or pull from Git) and run:

```powershell
.\run_benchmark.ps1
```

The script automatically compiles (or runs) the `sm_75 + sm_89` fatbinary and outputs `results_summary_NVIDIA_GeForce_RTX_4060.csv`. Fill in the comparison table below once your teammate runs it:

| Test Case | GTX 1650 Shared `16×16` Kernel (ms) | GTX 1650 Total (ms) | RTX 4060 Shared `16×16` Kernel (ms) | RTX 4060 Total (ms) | RTX 4060 vs GTX 1650 Gain |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TC2 (`1000×1000`, `3×3`) | `1.3219` | `5.3350` | *TBD* | *TBD* | *TBD* |
| TC3 (`10000×10000`, `3×3`) | `22.6726` | `187.8706` | *TBD* | *TBD* | *TBD* |
| TC4 (`10×10000`, `5×5`) | `0.7787` | `3.1269` | *TBD* | *TBD* | *TBD* |
| TC5 (`10000×10`, `5×5`) | `0.8713` | `3.2603` | *TBD* | *TBD* | *TBD* |
| TC6 (`10000×10000`, `5×5`) | `27.7731` | `194.6533` | *TBD* | *TBD* | *TBD* |

*(Expected on RTX 4060: ~2–3× faster kernels thanks to 24 Ada SMs, 24 MB L2 cache, and 272 GB/s GDDR6 bandwidth, plus ~2–3× faster H2D/D2H transfers over PCIe 4.0.)*

---

## 8. Oral Defense Quick Reference (Key Questions Professors Ask)

1. **"How do you guarantee it is truly IN-PLACE on the GPU?"**
   - Only ONE $N \times M$ array is allocated on host (`h_F`) and ONE on GPU (`d_F`). Strictly interior cells of every block (~77–88% of pixels at `32×32`) are written directly back to `d_F` in Phase 1; only the $r$-thick inter-block seams are buffered in `d_hBuf` and row-compacted `d_vBuf` and committed in Phase 2.
2. **"Why is `__syncthreads()` required inside the Global Memory kernel when it doesn't use `__shared__` memory?"**
   - A thread block consists of multiple 32-thread warps scheduled asynchronously. Without `__syncthreads()` between reading neighbors from `d_F` and overwriting interior cells of `d_F`, a faster warp could overwrite an interior pixel before an adjacent warp in the same block finishes reading its original value (intra-block WAR race).
3. **"Why is there no race condition across different thread blocks?"**
   - In Phase 1, no block ever overwrites any pixel within distance $r$ of another block's edge — those seam pixels are written to `d_hBuf` / `d_vBuf`. The kernel launch boundary between Phase 1 and Phase 2 acts as an implicit grid-wide barrier, guaranteeing all blocks have finished reading original `d_F` before Phase 2 commits the seam pixels.
4. **"Why is there no corner double-write between `d_hBuf` and `d_vBuf`?"**
   - `store_delayed_border` uses an `if / else if / else` partition: horizontal seams (`d_hBuf`) take precedence over vertical seams (`d_vBuf`), and `d_vBuf` only allocates compacted non-H-seam rows (`vRows`), partitioning the $N \times M$ grid into 3 strictly disjoint sets with zero wasted bytes.
5. **"Why did you measure both `KernelMs` and `TotalMs`?"**
   - `KernelMs` (`cudaEvent`) isolates pure GPU computation/VRAM throughput (up to **153.9×** speedup), whereas `TotalMs` includes PCIe H2D + D2H transfer latency (~165 ms for 763 MB round-trip, still **22.0×** speedup on `10000×10000 k=5`).
