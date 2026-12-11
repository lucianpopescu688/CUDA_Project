/*
 * =============================================================================
 * Parallel and Distributed Programming (DPP) — CUDA Project (Laboratory 2)
 * In-Place 2D Matrix Convolution in CUDA (C++ / CUDA C)
 * =============================================================================
 *
 * Problem Summary:
 *   Given an input matrix F(N x M) and an odd convolution kernel C(k x k),
 *   compute the 2D convolution directly IN-PLACE inside F's memory using
 *   clamped virtual borders:
 *       F_clamped(r, c) = F[clamp(r, 0, N - 1), clamp(c, 0, M - 1)]
 *   Strict Memory Constraint (Lab 2):
 *       NO second full O(N * M) output matrix is allocated on host or device.
 *
 * Implemented Variants:
 *   1. sequential — CPU in-place convolution using an O(k * M) rolling ring
 *                   buffer of (radius + 1) rows + 1 output row.
 *   2. global     — CUDA 2D-Tiled Delayed-Border In-Place using global memory:
 *                     * Phase 1: Each thread reads its k x k neighborhood from
 *                       d_F into a register, synchronizes via __syncthreads()
 *                       (preventing intra-block WAR races across warps), writes
 *                       strictly interior tile pixels directly in-place to d_F,
 *                       and stores inter-block boundary pixels in compact seam
 *                       buffers (d_hBuf, d_vBuf).
 *                     * Implicit grid-wide barrier at kernel boundary.
 *                     * Phase 2: Lightweight commit kernels copy buffered seam
 *                       pixels into d_F.
 *   3. shared     — CUDA 2D-Tiled Delayed-Border In-Place using GPU memory
 *                   hierarchy optimizations:
 *                     * Kernel C(k x k) resides in __constant__ memory.
 *                     * Each thread block cooperatively loads its
 *                       (blockDim.y + 2*r) x (blockDim.x + 2*r) tile (with
 *                       clamped virtual borders pre-applied) into __shared__
 *                       memory, eliminating redundant global memory reads.
 *                     * Same race-free 2-phase delayed-border commit strategy.
 *
 * Portability:
 *   Compiled as a fatbinary targeting both GTX 1650 (sm_75) and RTX 4060
 *   (sm_89) plus forward-compatible PTX. No code edits needed between GPUs.
 * =============================================================================
 */

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

// Maximum supported odd kernel dimension (k <= 15 => 225 ints = 900 bytes in constant memory)
constexpr int MAX_KERNEL_DIM = 15;
constexpr int MAX_KERNEL_ELEMS = MAX_KERNEL_DIM * MAX_KERNEL_DIM;

// Read-only constant memory for the convolution kernel C (broadcast-cached per warp)
__constant__ int d_C_const[MAX_KERNEL_ELEMS];

// -----------------------------------------------------------------------------
// CUDA Error Checking Helper
// -----------------------------------------------------------------------------
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err__ = (call);                                           \
        if (err__ != cudaSuccess) {                                           \
            std::cerr << "CUDA Error at " << __FILE__ << ":" << __LINE__      \
                      << " -> " << cudaGetErrorString(err__) << "\n";         \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

// -----------------------------------------------------------------------------
// Fast Buffered Plain-Text File I/O (Standard Space-Separated Integer Format)
// -----------------------------------------------------------------------------
// Resolves relative paths cleanly whether run from project root or subfolder.
static std::string resolve_input_path(const std::string& filename) {
    if (FILE* f = std::fopen(filename.c_str(), "rb")) {
        std::fclose(f);
        return filename;
    }
    std::string parent = "../" + filename;
    if (FILE* f = std::fopen(parent.c_str(), "rb")) {
        std::fclose(f);
        return parent;
    }
    return filename;
}

class FastIntReader {
public:
    explicit FastIntReader(const std::string& path) : buf_(16 * 1024 * 1024) {
        file_ = std::fopen(path.c_str(), "rb");
    }
    ~FastIntReader() {
        if (file_) std::fclose(file_);
    }
    bool good() const { return file_ != nullptr; }

    inline bool next_int(int& out) {
        while (true) {
            if (pos_ >= len_ && !refill()) return false;
            while (pos_ < len_ && static_cast<unsigned char>(buf_[pos_]) <= ' ') ++pos_;
            if (pos_ < len_) break;
        }

        int sign = 1;
        char c = buf_[pos_];
        if (c == '-') {
            sign = -1;
            ++pos_;
            if (pos_ >= len_ && !refill()) return false;
        } else if (c == '+') {
            ++pos_;
            if (pos_ >= len_ && !refill()) return false;
        }

        int val = 0;
        bool has_digit = false;
        while (true) {
            while (pos_ < len_) {
                unsigned char ch = static_cast<unsigned char>(buf_[pos_]);
                if (ch < '0' || ch > '9') {
                    if (!has_digit) return false;
                    out = sign * val;
                    return true;
                }
                val = val * 10 + (ch - '0');
                has_digit = true;
                ++pos_;
            }
            if (!refill()) {
                if (!has_digit) return false;
                out = sign * val;
                return true;
            }
        }
    }

    // Reads the first non-empty header line (supports both "N M" and single "k")
    bool read_header(int& rows, int& cols) {
        if (!file_) return false;
        std::string line;
        while (true) {
            if (pos_ >= len_ && !refill()) break;
            char c = buf_[pos_++];
            if (c == '\n') {
                if (line.find_first_not_of(" \t\r") != std::string::npos) break;
                line.clear();
            } else {
                line.push_back(c);
            }
        }
        if (line.empty()) return false;
        std::stringstream ss(line);
        if (!(ss >> rows)) return false;
        if (!(ss >> cols)) cols = rows;
        return rows > 0 && cols > 0;
    }

private:
    inline bool refill() {
        len_ = std::fread(buf_.data(), 1, buf_.size(), file_);
        pos_ = 0;
        return len_ > 0;
    }

    FILE* file_ = nullptr;
    std::vector<char> buf_;
    size_t pos_ = 0;
    size_t len_ = 0;
};

static bool read_matrix_flat(const std::string& filename, std::vector<int>& data, int& rows, int& cols) {
    std::string resolved = resolve_input_path(filename);
    FastIntReader reader(resolved);
    if (!reader.good()) return false;
    if (!reader.read_header(rows, cols)) return false;

    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    data.resize(total);
    int* dst = data.data();
    for (size_t i = 0; i < total; ++i) {
        if (!reader.next_int(dst[i])) return false;
    }
    return true;
}

static bool write_matrix_flat(const std::string& filename, const int* data, int rows, int cols) {
    FILE* f = std::fopen(filename.c_str(), "wb");
    if (!f) return false;

    static const char DIGITS_2[201] =
        "0001020304050607080910111213141516171819"
        "2021222324252627282930313233343536373839"
        "4041424344454647484950515253545556575859"
        "6061626364656667686970717273747576777879"
        "8081828384858687888990919293949596979899";

    constexpr size_t BUF_CAP = 16 * 1024 * 1024;
    constexpr size_t FLUSH_THRESHOLD = BUF_CAP - 64;
    std::vector<char> buf(BUF_CAP);
    char* out = buf.data();
    size_t pos = 0;

    auto flush = [&]() {
        if (pos > 0) {
            std::fwrite(out, 1, pos, f);
            pos = 0;
        }
    };

    auto append_int = [&](int v) {
        if (pos >= FLUSH_THRESHOLD) flush();
        if (v == 0) {
            out[pos++] = '0';
            return;
        }
        unsigned int u;
        if (v < 0) {
            out[pos++] = '-';
            u = static_cast<unsigned int>(-(v + 1)) + 1u;
        } else {
            u = static_cast<unsigned int>(v);
        }
        char tmp[12];
        int len = 0;
        while (u >= 100) {
            unsigned int idx = (u % 100) * 2;
            u /= 100;
            tmp[len++] = DIGITS_2[idx + 1];
            tmp[len++] = DIGITS_2[idx];
        }
        if (u >= 10) {
            unsigned int idx = u * 2;
            tmp[len++] = DIGITS_2[idx + 1];
            tmp[len++] = DIGITS_2[idx];
        } else {
            tmp[len++] = static_cast<char>('0' + u);
        }
        while (len > 0) out[pos++] = tmp[--len];
    };

    append_int(rows);
    out[pos++] = ' ';
    append_int(cols);
    out[pos++] = '\n';

    for (int i = 0; i < rows; ++i) {
        const int* row_ptr = data + static_cast<size_t>(i) * cols;
        for (int j = 0; j < cols; ++j) {
            append_int(row_ptr[j]);
            out[pos++] = (j + 1 < cols) ? ' ' : '\n';
        }
    }

    flush();
    std::fclose(f);
    return true;
}

// Verifies that two output files have identical content (byte-for-byte chunked compare)
static bool verify_files_equal(const std::string& file1, const std::string& file2) {
    FILE* f1 = std::fopen(file1.c_str(), "rb");
    FILE* f2 = std::fopen(file2.c_str(), "rb");
    if (!f1 || !f2) {
        if (f1) std::fclose(f1);
        if (f2) std::fclose(f2);
        return false;
    }

    constexpr size_t CHUNK = 4 * 1024 * 1024;
    std::vector<char> b1(CHUNK), b2(CHUNK);
    bool equal = true;

    while (true) {
        size_t n1 = std::fread(b1.data(), 1, CHUNK, f1);
        size_t n2 = std::fread(b2.data(), 1, CHUNK, f2);
        if (n1 != n2) {
            equal = false;
            break;
        }
        if (n1 == 0) break;
        if (std::memcmp(b1.data(), b2.data(), n1) != 0) {
            equal = false;
            break;
        }
    }

    std::fclose(f1);
    std::fclose(f2);
    return equal;
}

// -----------------------------------------------------------------------------
// 1. CPU Sequential In-Place Convolution — Strictly O(k * M) Auxiliary Space
// -----------------------------------------------------------------------------
// Uses a rolling ring buffer of (r + 1) original rows + 1 temporary output row.
// At row i:
//   - Original rows [max(0, i - r) .. i] live in ring[src_r % (r + 1)].
//   - Original rows [i + 1 .. min(N - 1, i + r)] are still untouched in F.
// After computing row i into out_row, out_row is written in-place to F[i].
static size_t sequential_in_place(int* F, const int* C, int N, int M, int k) {
    const int r = k / 2;
    const int ring_slots = r + 1;

    std::vector<int> ring(static_cast<size_t>(ring_slots) * M);
    std::vector<int> out_row(static_cast<size_t>(M));
    const size_t aux_bytes = (ring.size() + out_row.size()) * sizeof(int);

    for (int i = 0; i < N; ++i) {
        // Save original row i into ring buffer before overwriting it
        std::memcpy(ring.data() + static_cast<size_t>(i % ring_slots) * M,
                    F + static_cast<size_t>(i) * M,
                    static_cast<size_t>(M) * sizeof(int));

        // Gather pointers to the k original input rows for row i (with clamping)
        const int* row_ptrs[MAX_KERNEL_DIM];
        for (int a = -r; a <= r; ++a) {
            int src_r = std::clamp(i + a, 0, N - 1);
            if (src_r <= i) {
                row_ptrs[a + r] = ring.data() + static_cast<size_t>(src_r % ring_slots) * M;
            } else {
                row_ptrs[a + r] = F + static_cast<size_t>(src_r) * M;
            }
        }

        // Fast split: clamped left edge, branchless interior, clamped right edge
        const int left_end = std::min(r, M);
        const int right_start = std::max(left_end, M - r);

        for (int j = 0; j < left_end; ++j) {
            int sum = 0;
            for (int a = 0; a < k; ++a) {
                const int* src = row_ptrs[a];
                const int* krow = C + a * k;
                for (int b = -r; b <= r; ++b) {
                    int sc = std::clamp(j + b, 0, M - 1);
                    sum += src[sc] * krow[b + r];
                }
            }
            out_row[j] = sum;
        }

        for (int j = left_end; j < right_start; ++j) {
            int sum = 0;
            for (int a = 0; a < k; ++a) {
                const int* src = row_ptrs[a] + (j - r);
                const int* krow = C + a * k;
                for (int b = 0; b < k; ++b) {
                    sum += src[b] * krow[b];
                }
            }
            out_row[j] = sum;
        }

        for (int j = right_start; j < M; ++j) {
            int sum = 0;
            for (int a = 0; a < k; ++a) {
                const int* src = row_ptrs[a];
                const int* krow = C + a * k;
                for (int b = -r; b <= r; ++b) {
                    int sc = std::clamp(j + b, 0, M - 1);
                    sum += src[sc] * krow[b + r];
                }
            }
            out_row[j] = sum;
        }

        // Commit computed row directly in-place into F[i]
        std::memcpy(F + static_cast<size_t>(i) * M,
                    out_row.data(),
                    static_cast<size_t>(M) * sizeof(int));
    }

    return aux_bytes;
}

// -----------------------------------------------------------------------------
// CUDA Helper Device Function: Route Computed Value to Interior vs Seam Buffer
// -----------------------------------------------------------------------------
// Partitions the N x M grid into 3 pairwise-disjoint sets with ZERO wasted overlap:
//   1. Horizontal inter-block seam cells -> written to d_hBuf (includes seam corners)
//   2. Vertical inter-block seam cells (strictly non-HSeam rows) -> compacted d_vBuf
//   3. Strictly interior tile cells -> written directly IN-PLACE to d_F!
__device__ __forceinline__ int compact_v_row_index(int blockY, int ty, int by, int r, int gridY) {
    if (gridY <= 1) return ty;
    if (blockY == 0) return ty;
    return (by - r) + (blockY - 1) * (by - 2 * r) + (ty - r);
}

__device__ __forceinline__ void store_delayed_border(
    int val,
    int row, int col,
    int N, int M, int r,
    int* __restrict__ d_F,
    int* __restrict__ d_hBuf,
    int* __restrict__ d_vBuf,
    size_t vStride)
{
    const int bx = blockDim.x;
    const int by = blockDim.y;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const bool isTopSeam    = (blockIdx.y > 0) && (ty < r);
    const bool isBottomSeam = (blockIdx.y + 1 < gridDim.y) && (ty >= by - r);
    const bool isLeftSeam   = (blockIdx.x > 0) && (tx < r);
    const bool isRightSeam  = (blockIdx.x + 1 < gridDim.x) && (tx >= bx - r);

    if (isTopSeam || isBottomSeam) {
        const int sy     = isTopSeam ? (blockIdx.y - 1) : blockIdx.y;
        const int localR = isTopSeam ? (r + ty) : (ty - (by - r));
        const size_t hRowIdx = static_cast<size_t>(sy) * (2 * r) + localR;
        d_hBuf[hRowIdx * M + col] = val;
    } else if (isLeftSeam || isRightSeam) {
        const int sx     = isLeftSeam ? (blockIdx.x - 1) : blockIdx.x;
        const int localC = isLeftSeam ? (r + tx) : (tx - (bx - r));
        const int vRowIdx = compact_v_row_index(blockIdx.y, ty, by, r, gridDim.y);
        const size_t vColIdx = static_cast<size_t>(sx) * (2 * r) + localC;
        d_vBuf[static_cast<size_t>(vRowIdx) * vStride + vColIdx] = val;
    } else {
        // Strictly interior to this thread block (or on outer matrix edge):
        // no other block reads this cell -> safe direct in-place write.
        d_F[static_cast<size_t>(row) * M + col] = val;
    }
}

// -----------------------------------------------------------------------------
// 2. CUDA Variant 1 — Global Memory 2D-Tiled Delayed-Border In-Place (Phase 1)
// -----------------------------------------------------------------------------
__global__ void conv_inplace_global_phase1(
    int* __restrict__ d_F,
    const int* __restrict__ d_C,
    int* __restrict__ d_hBuf,
    int* __restrict__ d_vBuf,
    int N, int M, int k,
    size_t vStride)
{
    const int r = k / 2;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    int sum = 0;
    if (row < N && col < M) {
        for (int a = -r; a <= r; ++a) {
            const int gRow = min(max(row + a, 0), N - 1);
            const size_t rowBase = static_cast<size_t>(gRow) * M;
            const int kRowBase = (a + r) * k;
            for (int b = -r; b <= r; ++b) {
                const int gCol = min(max(col + b, 0), M - 1);
                sum += d_F[rowBase + gCol] * d_C[kRowBase + (b + r)];
            }
        }
    }

    // CRITICAL BARRIER: All warps in this block must finish reading from d_F
    // before ANY thread overwrites interior cells of d_F in-place.
    __syncthreads();

    if (row < N && col < M) {
        store_delayed_border(sum, row, col, N, M, r, d_F, d_hBuf, d_vBuf, vStride);
    }
}

// -----------------------------------------------------------------------------
// 3. CUDA Variant 2 — Shared + Constant Memory Delayed-Border In-Place (Phase 1)
// -----------------------------------------------------------------------------
__global__ void conv_inplace_shared_phase1(
    int* __restrict__ d_F,
    int* __restrict__ d_hBuf,
    int* __restrict__ d_vBuf,
    int N, int M, int k,
    size_t vStride)
{
    extern __shared__ int s_tile[];

    const int r = k / 2;
    const int bx = blockDim.x;
    const int by = blockDim.y;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const int tileW = bx + 2 * r;
    const int tileH = by + 2 * r;
    const int totalTile = tileW * tileH;
    const int tid = ty * bx + tx;
    const int blockThreads = bx * by;

    const int baseRow = static_cast<int>(blockIdx.y) * by - r;
    const int baseCol = static_cast<int>(blockIdx.x) * bx - r;

    // Cooperatively load (by + 2*r) x (bx + 2*r) tile with virtual border clamping
    for (int idx = tid; idx < totalTile; idx += blockThreads) {
        const int sRow = idx / tileW;
        const int sCol = idx % tileW;
        const int gRow = min(max(baseRow + sRow, 0), N - 1);
        const int gCol = min(max(baseCol + sCol, 0), M - 1);
        s_tile[idx] = d_F[static_cast<size_t>(gRow) * M + gCol];
    }

    // Ensure the entire tile + halo is populated in shared memory before reading
    __syncthreads();

    const int row = static_cast<int>(blockIdx.y) * by + ty;
    const int col = static_cast<int>(blockIdx.x) * bx + tx;

    if (row < N && col < M) {
        int sum = 0;
        for (int a = 0; a < k; ++a) {
            const int* sRowPtr = &s_tile[(ty + a) * tileW + tx];
            const int* kRowPtr = &d_C_const[a * k];
            #pragma unroll
            for (int b = 0; b < k; ++b) {
                sum += sRowPtr[b] * kRowPtr[b];
            }
        }
        store_delayed_border(sum, row, col, N, M, r, d_F, d_hBuf, d_vBuf, vStride);
    }
}

// -----------------------------------------------------------------------------
// Phase 2 Commit Kernels (Run After Implicit Grid-Wide Kernel Boundary Barrier)
// -----------------------------------------------------------------------------
// Commits all horizontal inter-block seam rows from d_hBuf back into d_F.
__global__ void commit_h_seams(
    int* __restrict__ d_F,
    const int* __restrict__ d_hBuf,
    int N, int M, int by, int r, int numHSeams)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int hRowIdx = blockIdx.y * blockDim.y + threadIdx.y;
    const int totalHRows = numHSeams * 2 * r;

    if (col < M && hRowIdx < totalHRows) {
        const int sy     = hRowIdx / (2 * r);
        const int localR = hRowIdx % (2 * r);
        const int row    = (sy + 1) * by - r + localR;
        if (row < N) {
            d_F[static_cast<size_t>(row) * M + col] =
                d_hBuf[static_cast<size_t>(hRowIdx) * M + col];
        }
    }
}

// Commits all compacted vertical inter-block seam columns (strictly non-HSeam rows) into d_F.
__global__ void commit_v_seams(
    int* __restrict__ d_F,
    const int* __restrict__ d_vBuf,
    int N, int M, int bx, int by, int r,
    int gridY, int vRows, int numVSeams, size_t vStride)
{
    const int vColIdx = blockIdx.x * blockDim.x + threadIdx.x;
    const int vRowIdx = blockIdx.y * blockDim.y + threadIdx.y;
    const int totalVCols = numVSeams * 2 * r;

    if (vRowIdx < vRows && vColIdx < totalVCols) {
        int row = 0;
        if (gridY <= 1) {
            row = vRowIdx;
        } else if (vRowIdx < by - r) {
            row = vRowIdx;
        } else {
            const int rem       = vRowIdx - (by - r);
            const int midBlocks = gridY - 2;
            const int perMid    = by - 2 * r;
            if (perMid > 0 && rem < midBlocks * perMid) {
                const int byIdx = 1 + rem / perMid;
                const int ty    = r + (rem % perMid);
                row = byIdx * by + ty;
            } else {
                const int byIdx = gridY - 1;
                const int ty    = r + (rem - midBlocks * perMid);
                row = byIdx * by + ty;
            }
        }

        const int sx     = vColIdx / (2 * r);
        const int localC = vColIdx % (2 * r);
        const int col    = (sx + 1) * bx - r + localC;
        if (row < N && col < M) {
            d_F[static_cast<size_t>(row) * M + col] =
                d_vBuf[static_cast<size_t>(vRowIdx) * vStride + vColIdx];
        }
    }
}

// -----------------------------------------------------------------------------
// GPU Execution Wrapper (Measures BOTH Kernel-Only and Total GPU Time)
// -----------------------------------------------------------------------------
struct GpuResult {
    double kernel_ms = 0.0;
    double total_ms  = 0.0;
    size_t aux_bytes = 0;
    size_t mat_bytes = 0;
};

static GpuResult run_cuda_in_place(
    std::vector<int>& h_F,
    const std::vector<int>& h_C,
    int N, int M, int k,
    int blockDimSize,
    bool useShared)
{
    const int r = k / 2;
    if (blockDimSize < 2 * r) {
        std::cerr << "Error: blockDim (" << blockDimSize
                  << ") must be >= 2 * radius (" << (2 * r) << ").\n";
        std::exit(EXIT_FAILURE);
    }

    const int bx = blockDimSize;
    const int by = blockDimSize;
    const int gridX = (M + bx - 1) / bx;
    const int gridY = (N + by - 1) / by;

    const int numHSeams = std::max(0, gridY - 1);
    const int numVSeams = std::max(0, gridX - 1);

    const size_t matElems  = static_cast<size_t>(N) * M;
    const size_t matBytes  = matElems * sizeof(int);
    const size_t kernBytes = static_cast<size_t>(k) * k * sizeof(int);

    // Compact vertical seam row count: strictly excludes horizontal seam rows (zero wasted corner memory!)
    int vRows = 0;
    if (gridY <= 1) {
        vRows = N;
    } else {
        const int lastBlockRows = N - (gridY - 1) * by;
        vRows = (by - r) + (gridY - 2) * (by - 2 * r) + std::max(0, lastBlockRows - r);
    }

    const size_t hBufElems = static_cast<size_t>(numHSeams) * (2 * r) * M;
    const size_t vStride   = static_cast<size_t>(numVSeams) * (2 * r);
    const size_t vBufElems = static_cast<size_t>(vRows) * vStride;

    const size_t hBufBytes = hBufElems * sizeof(int);
    const size_t vBufBytes = vBufElems * sizeof(int);
    const size_t auxBytes  = hBufBytes + vBufBytes + kernBytes;

    // Allocate device memory (ONLY ONE full N x M matrix d_F + compact seam buffers)
    int* d_F = nullptr;
    int* d_C_global = nullptr;
    int* d_hBuf = nullptr;
    int* d_vBuf = nullptr;

    CUDA_CHECK(cudaMalloc(&d_F, matBytes));
    if (!useShared) CUDA_CHECK(cudaMalloc(&d_C_global, kernBytes));
    if (hBufBytes > 0) CUDA_CHECK(cudaMalloc(&d_hBuf, hBufBytes));
    if (vBufBytes > 0) CUDA_CHECK(cudaMalloc(&d_vBuf, vBufBytes));

    cudaEvent_t evTotalStart, evTotalStop, evKernelStart, evKernelStop;
    CUDA_CHECK(cudaEventCreate(&evTotalStart));
    CUDA_CHECK(cudaEventCreate(&evTotalStop));
    CUDA_CHECK(cudaEventCreate(&evKernelStart));
    CUDA_CHECK(cudaEventCreate(&evKernelStop));

    // --- START TOTAL GPU TIMER (H2D + Kernels + D2H) ---
    CUDA_CHECK(cudaEventRecord(evTotalStart));

    CUDA_CHECK(cudaMemcpy(d_F, h_F.data(), matBytes, cudaMemcpyHostToDevice));
    if (useShared) {
        CUDA_CHECK(cudaMemcpyToSymbol(d_C_const, h_C.data(), kernBytes));
    } else {
        CUDA_CHECK(cudaMemcpy(d_C_global, h_C.data(), kernBytes, cudaMemcpyHostToDevice));
    }

    dim3 block(bx, by);
    dim3 grid(gridX, gridY);

    // --- START KERNEL-ONLY TIMER (Phase 1 + Phase 2 Kernels) ---
    CUDA_CHECK(cudaEventRecord(evKernelStart));

    // Phase 1: Compute all elements; write interiors in-place, buffer inter-block seams
    if (useShared) {
        const size_t smemBytes = static_cast<size_t>(bx + 2 * r) * (by + 2 * r) * sizeof(int);
        conv_inplace_shared_phase1<<<grid, block, smemBytes>>>(
            d_F, d_hBuf, d_vBuf, N, M, k, vStride);
    } else {
        conv_inplace_global_phase1<<<grid, block>>>(
            d_F, d_C_global, d_hBuf, d_vBuf, N, M, k, vStride);
    }
    CUDA_CHECK(cudaGetLastError());

    // Phase 2: Commit buffered inter-block seams after implicit grid-wide barrier
    if (numHSeams > 0) {
        const int totalHRows = numHSeams * 2 * r;
        dim3 hBlock(256, 1);
        dim3 hGrid((M + hBlock.x - 1) / hBlock.x, totalHRows);
        commit_h_seams<<<hGrid, hBlock>>>(d_F, d_hBuf, N, M, by, r, numHSeams);
        CUDA_CHECK(cudaGetLastError());
    }
    if (numVSeams > 0 && vRows > 0) {
        const int totalVCols = numVSeams * 2 * r;
        dim3 vBlock(16, 16);
        dim3 vGrid((totalVCols + vBlock.x - 1) / vBlock.x, (vRows + vBlock.y - 1) / vBlock.y);
        commit_v_seams<<<vGrid, vBlock>>>(d_F, d_vBuf, N, M, bx, by, r, gridY, vRows, numVSeams, vStride);
        CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaEventRecord(evKernelStop));
    // --- END KERNEL-ONLY TIMER ---

    // Copy in-place result directly back into host h_F (no second host matrix!)
    CUDA_CHECK(cudaMemcpy(h_F.data(), d_F, matBytes, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventRecord(evTotalStop));
    CUDA_CHECK(cudaEventSynchronize(evTotalStop));
    // --- END TOTAL GPU TIMER ---

    float kernelMs = 0.0f, totalMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernelMs, evKernelStart, evKernelStop));
    CUDA_CHECK(cudaEventElapsedTime(&totalMs, evTotalStart, evTotalStop));

    CUDA_CHECK(cudaEventDestroy(evTotalStart));
    CUDA_CHECK(cudaEventDestroy(evTotalStop));
    CUDA_CHECK(cudaEventDestroy(evKernelStart));
    CUDA_CHECK(cudaEventDestroy(evKernelStop));

    if (d_vBuf) CUDA_CHECK(cudaFree(d_vBuf));
    if (d_hBuf) CUDA_CHECK(cudaFree(d_hBuf));
    if (d_C_global) CUDA_CHECK(cudaFree(d_C_global));
    CUDA_CHECK(cudaFree(d_F));

    GpuResult res;
    res.kernel_ms = static_cast<double>(kernelMs);
    res.total_ms  = static_cast<double>(totalMs);
    res.aux_bytes = auxBytes;
    res.mat_bytes = matBytes;
    return res;
}

static void print_gpu_info() {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count == 0) {
        std::cerr << "No CUDA-capable GPU detected.\n";
        std::exit(EXIT_FAILURE);
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "GPU_INFO|name=" << prop.name
              << "|cc=" << prop.major << "." << prop.minor
              << "|sms=" << prop.multiProcessorCount
              << "|vram_mb=" << (prop.totalGlobalMem / (1024ULL * 1024ULL))
              << "|smem_kb=" << (prop.sharedMemPerBlock / 1024ULL)
              << "|max_threads_per_block=" << prop.maxThreadsPerBlock
              << "\n";
}

// -----------------------------------------------------------------------------
// Main Entry Point
// -----------------------------------------------------------------------------
int main(int argc, char** argv) {
    std::string mode = (argc > 1) ? argv[1] : "all";
    if (mode == "info") {
        print_gpu_info();
        return 0;
    }

    int blockSize = 16;
    std::string matrixFile = "MatrixF.txt";
    std::string kernelFile = "ConvolutionM.txt";
    std::string seqRefFile = "output_seq.txt";
    std::string outFile    = (mode == "sequential") ? "output_seq.txt" : "output.txt";

    // Flexible CLI argument parsing:
    //   CudaConv.exe <mode> [blockSize] [matrixFile] [kernelFile] [outputFile]
    int strArgIdx = 0;
    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (!arg.empty() && std::isdigit(static_cast<unsigned char>(arg[0])) &&
            arg.find('.') == std::string::npos) {
            blockSize = std::stoi(arg);
        } else {
            if (strArgIdx == 0) matrixFile = arg;
            else if (strArgIdx == 1) kernelFile = arg;
            else if (strArgIdx == 2) outFile = arg;
            ++strArgIdx;
        }
    }

    // Read input matrices from disk (excluded from compute timing per course rules)
    std::vector<int> F, C;
    int N = 0, M = 0, kRows = 0, kCols = 0;
    if (!read_matrix_flat(matrixFile, F, N, M)) {
        std::cerr << "Error: Could not read input matrix file: " << matrixFile << "\n";
        return 1;
    }
    if (!read_matrix_flat(kernelFile, C, kRows, kCols) || kRows != kCols ||
        kRows % 2 == 0 || kRows > MAX_KERNEL_DIM) {
        std::cerr << "Error: Invalid odd convolution kernel file: " << kernelFile << "\n";
        return 1;
    }
    const int k = kRows;
    const size_t matBytes = static_cast<size_t>(N) * M * sizeof(int);

    // Initialize CUDA context once (excluded from transfer/kernel timing)
    if (mode != "sequential") {
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaFree(0));
    }

    if (mode == "sequential") {
        auto t0 = std::chrono::high_resolution_clock::now();
        size_t auxBytes = sequential_in_place(F.data(), C.data(), N, M, k);
        auto t1 = std::chrono::high_resolution_clock::now();
        double elapsedMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (!write_matrix_flat(outFile, F.data(), N, M)) {
            std::cerr << "Error: Failed to write " << outFile << "\n";
            return 1;
        }

        std::cout << std::fixed << std::setprecision(4)
                  << "METRIC|mode=sequential|block=1x1"
                  << "|kernel_ms=" << elapsedMs
                  << "|total_ms=" << elapsedMs
                  << "|aux_bytes=" << auxBytes
                  << "|mat_bytes=" << matBytes
                  << "|verify=BASELINE\n";
        return 0;
    }

    if (mode == "global" || mode == "shared") {
        const bool useShared = (mode == "shared");
        GpuResult res = run_cuda_in_place(F, C, N, M, k, blockSize, useShared);

        if (!write_matrix_flat(outFile, F.data(), N, M)) {
            std::cerr << "Error: Failed to write " << outFile << "\n";
            return 1;
        }

        std::string verifyStatus = "NO_REF";
        if (FILE* refCheck = std::fopen(seqRefFile.c_str(), "rb")) {
            std::fclose(refCheck);
            bool ok = verify_files_equal(outFile, seqRefFile);
            verifyStatus = ok ? "PASS" : "FAIL";
        }

        std::cout << std::fixed << std::setprecision(4)
                  << "METRIC|mode=" << mode
                  << "|block=" << blockSize << "x" << blockSize
                  << "|kernel_ms=" << res.kernel_ms
                  << "|total_ms=" << res.total_ms
                  << "|aux_bytes=" << res.aux_bytes
                  << "|mat_bytes=" << res.mat_bytes
                  << "|verify=" << verifyStatus << "\n";

        return (verifyStatus == "FAIL") ? 2 : 0;
    }

    if (mode == "all") {
        // Live demonstration mode: runs sequential, global, and shared sequentially
        // by reloading MatrixF.txt from disk before each in-place run (zero 2nd matrix in RAM!)
        print_gpu_info();
        std::cout << "Matrix F: " << N << " x " << M
                  << " | Kernel C: " << k << " x " << k
                  << " | CUDA Block: " << blockSize << " x " << blockSize << "\n"
                  << "------------------------------------------------------------------------\n";

        // 1. CPU Sequential
        auto t0 = std::chrono::high_resolution_clock::now();
        size_t seqAux = sequential_in_place(F.data(), C.data(), N, M, k);
        auto t1 = std::chrono::high_resolution_clock::now();
        double seqMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        write_matrix_flat(seqRefFile, F.data(), N, M);

        std::cout << std::fixed << std::setprecision(4)
                  << "[CPU Sequential]  Time: " << seqMs << " ms"
                  << " | Aux RAM: " << (seqAux / 1024.0) << " KB\n";

        // 2. CUDA Global Memory Delayed-Border In-Place
        read_matrix_flat(matrixFile, F, N, M);
        GpuResult gRes = run_cuda_in_place(F, C, N, M, k, blockSize, false);
        write_matrix_flat("output_global.txt", F.data(), N, M);
        bool gOk = verify_files_equal("output_global.txt", seqRefFile);

        std::cout << "[CUDA Global]     Kernel: " << gRes.kernel_ms << " ms ("
                  << std::setprecision(2) << (gRes.kernel_ms > 0 ? seqMs / gRes.kernel_ms : 0.0) << "x)"
                  << std::setprecision(4) << " | Total: " << gRes.total_ms << " ms ("
                  << std::setprecision(2) << (gRes.total_ms > 0 ? seqMs / gRes.total_ms : 0.0) << "x)"
                  << " | Aux VRAM: " << (gRes.aux_bytes / (1024.0 * 1024.0)) << " MB ("
                  << (100.0 * gRes.aux_bytes / gRes.mat_bytes) << "%)"
                  << " | Verify: " << (gOk ? "PASS" : "FAIL") << "\n";

        // 3. CUDA Shared + Constant Memory Delayed-Border In-Place
        read_matrix_flat(matrixFile, F, N, M);
        GpuResult sRes = run_cuda_in_place(F, C, N, M, k, blockSize, true);
        write_matrix_flat("output.txt", F.data(), N, M);
        bool sOk = verify_files_equal("output.txt", seqRefFile);

        std::cout << std::setprecision(4)
                  << "[CUDA Shared+Con] Kernel: " << sRes.kernel_ms << " ms ("
                  << std::setprecision(2) << (sRes.kernel_ms > 0 ? seqMs / sRes.kernel_ms : 0.0) << "x)"
                  << std::setprecision(4) << " | Total: " << sRes.total_ms << " ms ("
                  << std::setprecision(2) << (sRes.total_ms > 0 ? seqMs / sRes.total_ms : 0.0) << "x)"
                  << " | Aux VRAM: " << (sRes.aux_bytes / (1024.0 * 1024.0)) << " MB ("
                  << (100.0 * sRes.aux_bytes / sRes.mat_bytes) << "%)"
                  << " | Verify: " << (sOk ? "PASS" : "FAIL") << "\n";

        return (gOk && sOk) ? 0 : 2;
    }

    std::cerr << "Unknown mode: " << mode
              << ". Use: sequential | global | shared | all | info\n";
    return 1;
}
