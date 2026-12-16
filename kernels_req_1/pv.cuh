#ifndef __PV_CUH__
#define __PV_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"
#include <mma.h>

using namespace nvcuda;

//TF32 tileshape WMMA = 16x16, kstep = 8
#define WMMA_M 16                       // fragment rows
#define WMMA_N 16                       // fragment cols
#define WMMA_K 8                        // source tokens per slab

#define PV_BM 64                        // output tile rows (tokens) per block
#define PV_BN 64                        // output tile cols (head dims) per block
#define PV_BK 16                        // source tokens per Ps/Vs tile (K = inner dimension)
#define PV_WM 32                        // output rows per warp
#define PV_WN 32                        // output cols per warp
#define PV_WARPS_M (PV_BM / PV_WM)      // warps down the output tile (2)
#define PV_WARPS_N (PV_BN / PV_WN)      // warps across the output tile (2)
#define PV_FM (PV_WM / WMMA_M)          // fragments down per warp (2)
#define PV_FN (PV_WN / WMMA_N)          // fragments across per warp (2)
#define PV_THREADS (32 * PV_WARPS_M * PV_WARPS_N)   // 4 warps = 128 threads

// req_1: tensor cores using WMMA, TF32 inputs, FP32 accumulate
//   P: [B, NH, T, T]   V: [B, NH, T, HS]   out: [B, NH, T, HS]
//   Per head: out[T x HS] = P[T x T] * V[T x HS]
__global__ void __launch_bounds__(PV_THREADS)
pv_wmma_kernel(float* out, const float* P, const float* V, int T, int HS) {
    __shared__ __align__(32) float Ps[PV_BM][PV_BK];
    __shared__ __align__(32) float Vs[PV_BK][PV_BN];
    __shared__ __align__(32) float Cs[PV_BM][PV_BN];

    // this block's head
    const int currHead = blockIdx.z;
    const float* blockP = P + (size_t)currHead * T * T;
    const float* blockV = V + (size_t)currHead * T * HS;
    float* headOut = out + (size_t)currHead * T * HS;

    // this thread's warp, and where that warp's 32x32 region is within output tile
    const int tid = threadIdx.x;
    const int warpId  = tid / 32;
    const int warpRow = warpId / PV_WARPS_N;
    const int warpCol = warpId % PV_WARPS_N;

    // where this block's 64x64 output tile sits in the head's out matrix
    const int tileRow0 = blockIdx.y * PV_BM;
    const int tileCol0 = blockIdx.x * PV_BN;

    // the warp's 2x2 fragments, each a 16x16 running sum
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> accFrag[PV_FM][PV_FN];
    for (int i = 0; i < PV_FM; ++i) {
        for (int j = 0; j < PV_FN; ++j)
            wmma::fill_fragment(accFrag[i][j], 0.0f);
    }

    for (int gk0 = 0; gk0 < T; gk0 += PV_BK) {   // gk0 = first source token of this tile
        // load Ps tile: 64x16, 8 values per thread
        for (int l = 0; l < (PV_BM * PV_BK) / PV_THREADS; ++l) {
            int i = tid + l * PV_THREADS;
            int r = i / PV_BK;
            int c = i % PV_BK;
            int gr = tileRow0 + r;
            int gk = gk0 + c;
            Ps[r][c] = (gr < T && gk < T) ? blockP[(size_t)gr * T + gk] : 0.0f;
        }
        // load Vs tile: 16x64, 8 values per thread
        for (int l = 0; l < (PV_BK * PV_BN) / PV_THREADS; ++l) {
            int i = tid + l * PV_THREADS;
            int r = i / PV_BN;
            int c = i % PV_BN;
            int gk = gk0 + r;
            int gc = tileCol0 + c;
            Vs[r][c] = (gk < T && gc < HS) ? blockV[(size_t)gk * HS + gc] : 0.0f;
        }
        __syncthreads();

        // each fragment needs all 16 source tokens of this tile, taken as 2 slabs of 8
        // kk = 0 for first slab, kk = 8 for second
        for (int kk = 0; kk < PV_BK; kk += WMMA_K) {
            // aSlab[i]: the P slab (16 tokens x 8 source tokens), used for warp's fragment row i
            // bSlab[j]: the V slab (8 source tokens x 16 dims), used for warp's fragment column j
            wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, wmma::precision::tf32, wmma::row_major> aSlab[PV_FM];
            wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, wmma::precision::tf32, wmma::row_major> bSlab[PV_FN];

            // load the P slab for each fragment row
            for (int i = 0; i < PV_FM; ++i) {
                wmma::load_matrix_sync(aSlab[i], &Ps[warpRow * PV_WM + i * WMMA_M][kk], PV_BK);
                for (int t = 0; t < aSlab[i].num_elements; ++t)
                    aSlab[i].x[t] = wmma::__float_to_tf32(aSlab[i].x[t]);
            }
            // load the V slab for each fragment column
            for (int j = 0; j < PV_FN; ++j) {
                wmma::load_matrix_sync(bSlab[j], &Vs[kk][warpCol * PV_WN + j * WMMA_N], PV_BN);
                for (int t = 0; t < bSlab[j].num_elements; ++t)
                    bSlab[j].x[t] = wmma::__float_to_tf32(bSlab[j].x[t]);
            }
            // each fragment adds its row's P slab x its column's V slab
            for (int i = 0; i < PV_FM; ++i) {
                for (int j = 0; j < PV_FN; ++j)
                    wmma::mma_sync(accFrag[i][j], aSlab[i], bSlab[j], accFrag[i][j]);
            }
        }
        __syncthreads();
    }

    // fragment sums complete, write results to Cs, done to allow bounds checking before writing into global
    for (int i = 0; i < PV_FM; ++i)
        for (int j = 0; j < PV_FN; ++j)
            wmma::store_matrix_sync(&Cs[warpRow * PV_WM + i * WMMA_M][warpCol * PV_WN + j * WMMA_N],
                                    accFrag[i][j], PV_BN, wmma::mem_row_major);
    __syncthreads();

    // write output to global
    for (int idx = tid; idx < PV_BM * PV_BN; idx += PV_THREADS) {
        int r = idx / PV_BN;
        int c = idx % PV_BN;
        int gr = tileRow0 + r;
        int gc = tileCol0 + c;
        if (gr < T && gc < HS) headOut[(size_t)gr * HS + gc] = Cs[r][c];
    }
}

void pv_forward(float* out, const float* P, const float* V, int B, int T, int NH, int HS) {
    dim3 block(PV_THREADS);
    dim3 grid(CEIL_DIV(HS, PV_BN), CEIL_DIV(T, PV_BM), B * NH);   // dims, tokens, heads
    pv_wmma_kernel<<<grid, block>>>(out, P, V, T, HS);
    cudaCheck(cudaGetLastError());
}

#endif // __PV_CUH__