#ifndef __MATMUL_KERNEL_CUH__
#define __MATMUL_KERNEL_CUH__

// kernels_final matmul: out = inp @ weight^T + bias
//   inp:    [BT, C]   (BT = B * T, one row per token)
//   weight: [OC, C]   (row oc holds all the weights for output oc)
//   bias:   [OC]      (may be NULL: only the final logits layer has no bias)
//   out:    [BT, OC]
//
// matmul_forward picks one of four paths:
//   1. KV-cached prefill, logits layer: only the last prompt token's logits are used to pick
//      the next token, so only that row per sequence is computed (matrix-vector kernel).
//   2. BT <= GEMV_MAX_ROWS (decode): matmul_gemv_kernel, one warp per output column,
//      float4 loads, each weight read once. Decode is limited by reading the weights.
//   3. Prefill-sized matmuls (BT >= 64): matmul_big_kernel, 128x128 block tile, 8x8 outputs
//      per thread, float4 shared-memory reads (16 smem loads per 64 FMAs), padded tiles (op_12),
//      float4 global loads (op_19), and Split-K (op_10) when the grid is smaller than the GPU.
//   4. Everything else: matmul_tiled_kernel, which combines
//       req_0  shared-memory + register tiling (64x64 block tile, 4x4 outputs per thread)
//       op_12  shared-memory padding (SMEM_PAD = 2: conflict-free with the float4 loader too)
//       op_9   __restrict__ on every pointer
//       op_19  float4 global loads (needs op_13's aligned gpt2.cuh; scalar fallback otherwise)
//       op_10  Split-K over gridDim.z when the grid has fewer blocks than SMs
//       op_7   every tile size is a -D build option, set from the sweep
// No cuBLAS, CUTLASS or other NVIDIA libraries.

#include <cuda_runtime.h>
#include <stdint.h>
#include "../utils/cuda_utils.cuh"

// KV-cache state, defined in gpt2.cuh (same declarations as attention_kv_cache_template.cuh)
extern bool g_enable_kv_cache;
extern bool g_is_prefill;

#define MATMUL_BLOCK_DIM 16

// ---- op_7: tile configuration for the general kernel, overridable at build time ----
#ifndef TILE_M
#define TILE_M 64
#endif
#ifndef TILE_N
#define TILE_N 64
#endif
#ifndef TILE_K
#define TILE_K 16
#endif
#ifndef REG_M
#define REG_M 4
#endif
#ifndef REG_N
#define REG_N 4
#endif

// ---- op_12: shared-memory padding ----
#ifndef SMEM_PAD
#define SMEM_PAD 2
#endif

// ---- op_10: Split-K ----
#ifndef NUM_SM
#define NUM_SM 84
#endif
#ifndef SPLIT_K
#define SPLIT_K 8
#endif

// ---- decode path ----
#ifndef GEMV_MAX_ROWS
#define GEMV_MAX_ROWS 8
#endif
#define GEMV_WARPS 8

// ---- big-tile path ----
#define BIG_BM 128
#define BIG_BN 128
#define BIG_BK 8
#define BIG_PAD 4        // 128 + 4: conflict-free transposed float4 stores, rows stay 16-byte aligned
#ifndef USE_BIG_TILE
#define USE_BIG_TILE 1   // build with -DUSE_BIG_TILE=0 to compare against the general kernel only
#endif

static_assert(TILE_K % 4 == 0, "float4 loader needs TILE_K to be a multiple of 4");
static_assert(TILE_M % REG_M == 0 && TILE_N % REG_N == 0, "tile must divide evenly into threads");


// ======================= general kernel (req_0 + op_12/9/19/10/7) =======================
template <bool VEC>
__global__ void matmul_tiled_kernel(float* __restrict__ out,
                                    const float* __restrict__ inp,
                                    const float* __restrict__ weight,
                                    const float* __restrict__ bias,
                                    int BT, int C, int OC, int kPerSplit) {

    __shared__ float inp_s[TILE_K][TILE_M + SMEM_PAD];
    __shared__ float w_s[TILE_K][TILE_N + SMEM_PAD];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * blockDim.x + tx;
    int numThreads = blockDim.x * blockDim.y;

    int blockRow = blockIdx.y * TILE_M;
    int blockCol = blockIdx.x * TILE_N;

    int kBegin = blockIdx.z * kPerSplit;
    int kEnd   = min(C, kBegin + kPerSplit);

    float acc[REG_M][REG_N];
    #pragma unroll
    for (int i = 0; i < REG_M; i++)
        #pragma unroll
        for (int j = 0; j < REG_N; j++)
            acc[i][j] = 0.0f;

    for (int k0 = kBegin; k0 < kEnd; k0 += TILE_K) {

        if (VEC) {
            for (int l = tid; l < TILE_M * TILE_K / 4; l += numThreads) {
                int r  = l / (TILE_K / 4);
                int kk = (l % (TILE_K / 4)) * 4;
                int row = blockRow + r;
                int k = k0 + kk;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (row < BT && k < C)
                    v = *reinterpret_cast<const float4*>(&inp[(size_t)row * C + k]);
                inp_s[kk + 0][r] = v.x;
                inp_s[kk + 1][r] = v.y;
                inp_s[kk + 2][r] = v.z;
                inp_s[kk + 3][r] = v.w;
            }
            for (int l = tid; l < TILE_N * TILE_K / 4; l += numThreads) {
                int n  = l / (TILE_K / 4);
                int kk = (l % (TILE_K / 4)) * 4;
                int col = blockCol + n;
                int k = k0 + kk;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (col < OC && k < C)
                    v = *reinterpret_cast<const float4*>(&weight[(size_t)col * C + k]);
                w_s[kk + 0][n] = v.x;
                w_s[kk + 1][n] = v.y;
                w_s[kk + 2][n] = v.z;
                w_s[kk + 3][n] = v.w;
            }
        } else {
            for (int l = tid; l < TILE_M * TILE_K; l += numThreads) {
                int r = l / TILE_K, kk = l % TILE_K;
                int row = blockRow + r, k = k0 + kk;
                inp_s[kk][r] = (row < BT && k < C) ? inp[(size_t)row * C + k] : 0.0f;
            }
            for (int l = tid; l < TILE_N * TILE_K; l += numThreads) {
                int n = l / TILE_K, kk = l % TILE_K;
                int col = blockCol + n, k = k0 + kk;
                w_s[kk][n] = (col < OC && k < C) ? weight[(size_t)col * C + k] : 0.0f;
            }
        }

        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < TILE_K; kk++) {
            float a_reg[REG_M];
            float b_reg[REG_N];
            #pragma unroll
            for (int i = 0; i < REG_M; i++)
                a_reg[i] = inp_s[kk][ty + i * (TILE_M / REG_M)];
            #pragma unroll
            for (int j = 0; j < REG_N; j++)
                b_reg[j] = w_s[kk][tx + j * (TILE_N / REG_N)];
            #pragma unroll
            for (int i = 0; i < REG_M; i++)
                #pragma unroll
                for (int j = 0; j < REG_N; j++)
                    acc[i][j] += a_reg[i] * b_reg[j];
        }

        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < REG_M; i++) {
        int row = blockRow + ty + i * (TILE_M / REG_M);
        if (row >= BT) continue;
        #pragma unroll
        for (int j = 0; j < REG_N; j++) {
            int col = blockCol + tx + j * (TILE_N / REG_N);
            if (col >= OC) continue;
            float val = acc[i][j];
            if (bias != NULL && blockIdx.z == 0) val += bias[col];
            if (gridDim.z > 1) atomicAdd(&out[(size_t)row * OC + col], val);
            else               out[(size_t)row * OC + col] = val;
        }
    }
}


// ======================= big-tile kernel (large prefill matmuls) =======================
// 256 threads as 16x16. Each thread owns an 8x8 output block split into four 4x4 quadrants:
// rows ty*4 + {0..3} and 64 + ty*4 + {0..3}, columns tx*4 + {0..3} and 64 + tx*4 + {0..3},
// so every shared-memory read is a float4. Needs C % 4 == 0 and 16-byte aligned pointers.
__global__ void __launch_bounds__(256)
matmul_big_kernel(float* __restrict__ out,
                  const float* __restrict__ inp,
                  const float* __restrict__ weight,
                  const float* __restrict__ bias,
                  int BT, int C, int OC, int kPerSplit) {

    __shared__ __align__(16) float As[BIG_BK][BIG_BM + BIG_PAD];
    __shared__ __align__(16) float Bs[BIG_BK][BIG_BN + BIG_PAD];

    int tx  = threadIdx.x % 16;
    int ty  = threadIdx.x / 16;
    int tid = threadIdx.x;

    int blockRow = blockIdx.y * BIG_BM;
    int blockCol = blockIdx.x * BIG_BN;

    // loader: one float4 per thread per tile (128 rows x 8 k = 256 float4)
    int ld_r  = tid / 2;          // 0..127
    int ld_kq = (tid % 2) * 4;    // 0 or 4

    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        #pragma unroll
        for (int j = 0; j < 8; j++)
            acc[i][j] = 0.0f;

    // op_10 Split-K: blockIdx.z handles K range [kBegin, kEnd)
    int kBegin = blockIdx.z * kPerSplit;
    int kEnd   = min(C, kBegin + kPerSplit);

    for (int k0 = kBegin; k0 < kEnd; k0 += BIG_BK) {
        int k = k0 + ld_kq;

        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        int row = blockRow + ld_r;
        if (row < BT && k < C)
            a = *reinterpret_cast<const float4*>(&inp[(size_t)row * C + k]);
        As[ld_kq + 0][ld_r] = a.x;
        As[ld_kq + 1][ld_r] = a.y;
        As[ld_kq + 2][ld_r] = a.z;
        As[ld_kq + 3][ld_r] = a.w;

        float4 b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        int col = blockCol + ld_r;
        if (col < OC && k < C)
            b = *reinterpret_cast<const float4*>(&weight[(size_t)col * C + k]);
        Bs[ld_kq + 0][ld_r] = b.x;
        Bs[ld_kq + 1][ld_r] = b.y;
        Bs[ld_kq + 2][ld_r] = b.z;
        Bs[ld_kq + 3][ld_r] = b.w;

        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BIG_BK; kk++) {
            float ar[8], br[8];
            float4 t;
            t = *reinterpret_cast<const float4*>(&As[kk][ty * 4]);      ar[0] = t.x; ar[1] = t.y; ar[2] = t.z; ar[3] = t.w;
            t = *reinterpret_cast<const float4*>(&As[kk][64 + ty * 4]); ar[4] = t.x; ar[5] = t.y; ar[6] = t.z; ar[7] = t.w;
            t = *reinterpret_cast<const float4*>(&Bs[kk][tx * 4]);      br[0] = t.x; br[1] = t.y; br[2] = t.z; br[3] = t.w;
            t = *reinterpret_cast<const float4*>(&Bs[kk][64 + tx * 4]); br[4] = t.x; br[5] = t.y; br[6] = t.z; br[7] = t.w;
            #pragma unroll
            for (int i = 0; i < 8; i++)
                #pragma unroll
                for (int j = 0; j < 8; j++)
                    acc[i][j] += ar[i] * br[j];
        }

        __syncthreads();
    }

    // write back: each thread writes four float4s per output row (when OC % 4 == 0, checked on host)
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int row = blockRow + (i < 4 ? ty * 4 + i : 64 + ty * 4 + (i - 4));
        if (row >= BT) continue;
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            int col = blockCol + h * 64 + tx * 4;
            if (col >= OC) continue;               // OC % 4 == 0, so col < OC means col+3 < OC
            float4 v = make_float4(acc[i][h * 4 + 0], acc[i][h * 4 + 1], acc[i][h * 4 + 2], acc[i][h * 4 + 3]);
            if (bias != NULL && blockIdx.z == 0) {   // bias added once, by the first K slice
                v.x += bias[col + 0]; v.y += bias[col + 1];
                v.z += bias[col + 2]; v.w += bias[col + 3];
            }
            float* dst = &out[(size_t)row * OC + col];
            if (gridDim.z > 1) {                     // Split-K: slices are summed with atomics
                atomicAdd(dst + 0, v.x); atomicAdd(dst + 1, v.y);
                atomicAdd(dst + 2, v.z); atomicAdd(dst + 3, v.w);
            } else {
                *reinterpret_cast<float4*>(dst) = v;
            }
        }
    }
}


// ======================= matrix-vector kernel (decode, last-token logits) =======================
// One warp computes one output column for `rows` (<= GEMV_MAX_ROWS) rows. Row r reads
// inp + r * inpStride and writes out + r * outStride, so it can also pick out the last
// token of each sequence in a prefill batch. Each weight row is read from DRAM once.
template <bool VEC>
__global__ void matmul_gemv_kernel(float* __restrict__ out,
                                   const float* __restrict__ inp,
                                   const float* __restrict__ weight,
                                   const float* __restrict__ bias,
                                   int rows, int C, int OC,
                                   size_t inpStride, size_t outStride) {
    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int o = blockIdx.x * GEMV_WARPS + warp;
    if (o >= OC) return;                       // whole warp leaves together

    float acc[GEMV_MAX_ROWS];
    #pragma unroll
    for (int r = 0; r < GEMV_MAX_ROWS; r++) acc[r] = 0.0f;

    const float* w_row = weight + (size_t)o * C;

    if (VEC) {
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        int C4 = C / 4;
        for (int k = lane; k < C4; k += 32) {
            float4 w = w4[k];
            #pragma unroll
            for (int r = 0; r < GEMV_MAX_ROWS; r++) {
                if (r < rows) {
                    float4 x = reinterpret_cast<const float4*>(inp + r * inpStride)[k];
                    acc[r] += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
                }
            }
        }
    } else {
        for (int k = lane; k < C; k += 32) {
            float w = w_row[k];
            #pragma unroll
            for (int r = 0; r < GEMV_MAX_ROWS; r++)
                if (r < rows) acc[r] += w * inp[r * inpStride + k];
        }
    }

    float b = (bias != NULL) ? bias[o] : 0.0f;
    #pragma unroll
    for (int r = 0; r < GEMV_MAX_ROWS; r++) {
        if (r < rows) {                        // uniform across the warp, shuffles stay converged
            float v = acc[r];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_xor_sync(0xffffffff, v, off);
            if (lane == 0) out[r * outStride + o] = v + b;
        }
    }
}


static inline bool matmul_aligned16(const void* p) {
    return ((uintptr_t)p & 15) == 0;
}

static inline void launch_gemv(float* out, const float* inp, const float* weight, const float* bias,
                               int rows, int C, int OC, size_t inpStride, size_t outStride) {
    bool vec = (C % 4 == 0) && (inpStride % 4 == 0) && matmul_aligned16(inp) && matmul_aligned16(weight);
    dim3 block(GEMV_WARPS * 32);
    dim3 grid(CEIL_DIV(OC, GEMV_WARPS));
    if (vec) matmul_gemv_kernel<true ><<<grid, block>>>(out, inp, weight, bias, rows, C, OC, inpStride, outStride);
    else     matmul_gemv_kernel<false><<<grid, block>>>(out, inp, weight, bias, rows, C, OC, inpStride, outStride);
}

// Launch kernel here
void matmul_forward(float* out, const float* inp, const float* weight, const float* bias,
                    int B, int T, int C, int OC) {
    int BT = B * T;

    // 1. KV-cached prefill of the logits layer (the only matmul without a bias):
    //    the next token is chosen from row T-1 of each sequence, so compute just those rows.
    //    Uncached passes (g_enable_kv_cache == false) still compute every row.
    if (bias == NULL && g_enable_kv_cache && g_is_prefill && T > 1 && B <= GEMV_MAX_ROWS) {
        launch_gemv(out + (size_t)(T - 1) * OC, inp + (size_t)(T - 1) * C, weight, NULL,
                    B, C, OC, (size_t)T * C, (size_t)T * OC);
        cudaGetLastError();
        return;
    }

    // 2. decode: matrix-vector
    if (BT <= GEMV_MAX_ROWS) {
        launch_gemv(out, inp, weight, bias, BT, C, OC, (size_t)C, (size_t)OC);
        cudaGetLastError();
        return;
    }

    bool vec = (C % 4 == 0) && matmul_aligned16(inp) && matmul_aligned16(weight);

    // 3. big tiles (prefill-sized matmuls). When the grid has fewer blocks than SMs, split K
    //    across blockIdx.z (op_10) until it fills the GPU, keeping each slice a multiple of BIG_BK.
    int bgx = CEIL_DIV(OC, BIG_BN), bgy = CEIL_DIV(BT, BIG_BM);
    if (USE_BIG_TILE && vec && OC % 4 == 0 && matmul_aligned16(out) && BT >= BIG_BM / 2) {
        int blocks = bgx * bgy;
        int splitK = 1;
        if (blocks < NUM_SM) {
            int want = CEIL_DIV(NUM_SM, blocks);
            for (int s = want; s <= 16; s++)                 // smallest split >= want that divides C evenly
                if (C % (s * BIG_BK) == 0 && C / s >= 64) { splitK = s; break; }
            if (splitK == 1)
                for (int s = want - 1; s > 1; s--)           // otherwise the largest one below it
                    if (C % (s * BIG_BK) == 0 && C / s >= 64) { splitK = s; break; }
        }
        if (splitK > 1)
            cudaMemsetAsync(out, 0, (size_t)BT * OC * sizeof(float));
        matmul_big_kernel<<<dim3(bgx, bgy, splitK), 256>>>(out, inp, weight, bias, BT, C, OC, C / splitK);
        cudaGetLastError();
        return;
    }

    // 4. general tiled kernel, with Split-K when the grid can't fill the GPU
    int gx = CEIL_DIV(OC, TILE_N);
    int gy = CEIL_DIV(BT, TILE_M);
    int splitK = (gx * gy < NUM_SM && C % (SPLIT_K * TILE_K) == 0) ? SPLIT_K : 1;
    int kPerSplit = C / splitK;

    if (splitK > 1)
        cudaMemsetAsync(out, 0, (size_t)BT * OC * sizeof(float));

    dim3 block(TILE_N / REG_N, TILE_M / REG_M);
    dim3 grid(gx, gy, splitK);
    if (vec) matmul_tiled_kernel<true ><<<grid, block>>>(out, inp, weight, bias, BT, C, OC, kPerSplit);
    else     matmul_tiled_kernel<false><<<grid, block>>>(out, inp, weight, bias, BT, C, OC, kPerSplit);
    cudaGetLastError();
}

#endif // __MATMUL_KERNEL_CUH__
