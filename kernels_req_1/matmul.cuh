#ifndef __MATMUL_KERNEL_CUH__
#define __MATMUL_KERNEL_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"
#include <mma.h>

using namespace nvcuda;

//TF32 tileshape WMMA = 16x16, kstep = 8
#define WMMA_M 16 
#define WMMA_N 16
#define WMMA_K 8

//each blk = 4warps in 2x2 layout = 32x32 tile 
#define TC_TILE_M 32
#define TC_TILE_N 32
#define TC_THREADS 128

// Computes out = inp @ weight^T + bias using Tensor Cores (TF32)
//   inp:    [BT, C]   (BT = B * T, one row per token) -> matrix A, row major
//   weight: [OC, C]   (row oc holds all the weights for output oc)
//                     -> this is W^T stored column major with ld = C
//   bias:   [OC]      (may be NULL, ex. for the final logits layer)
//   out:    [BT, OC]
__global__ void matmul_forward_kernel(float* out, const float* inp, const float* weight,
                                      const float* bias, int BT, int C, int OC) {

    __shared__ __align__(32) float a_s[TC_TILE_M][WMMA_K];
    __shared__ __align__(32) float b_s[TC_TILE_N][WMMA_K];
    __shared__ __align__(32) float c_s[TC_TILE_M][TC_TILE_N];

    int tid = threadIdx.x;
    int warpId = tid / 32;

    int warpRow = warpId / 2;   // 0 / 1
    int warpCol = warpId % 2;   // 0 /  1

    int blockRow = blockIdx.y * TC_TILE_M;
    int blockCol = blockIdx.x * TC_TILE_N;

    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k0 = 0; k0 < C; k0 += WMMA_K)
    {
        for (int l = tid; l < TC_TILE_M * WMMA_K; l += TC_THREADS)
        {
            int r = l / WMMA_K;
            int kk = l % WMMA_K;

            int row = blockRow + r;
            int k = k0 + kk;

            if (row < BT && k < C)
            {
                a_s[r][kk] = inp[(size_t)row * C + k];
            } else
            {
                a_s[r][kk] = 0.0f;
            }
        }

        // b tile loading
        for (int l = tid; l < TC_TILE_N * WMMA_K; l += TC_THREADS)
        {
            int n = l / WMMA_K;
            int kk = l % WMMA_K;

            int col = blockCol + n;
            int k = k0 + kk;

            if (col < OC && k < C)
            {
                b_s[n][kk] = weight[(size_t)col * C + k];
            } else
            {
                b_s[n][kk] = 0.0f;
            }
        }

        __syncthreads();

        wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K,
                       wmma::precision::tf32, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K,
                       wmma::precision::tf32, wmma::col_major> b_frag;

        wmma::load_matrix_sync(a_frag, &a_s[warpRow * WMMA_M][0], WMMA_K);
        wmma::load_matrix_sync(b_frag, &b_s[warpCol * WMMA_N][0], WMMA_K);

        for (int t = 0; t < a_frag.num_elements; t++)
        {
            a_frag.x[t] = wmma::__float_to_tf32(a_frag.x[t]);
        }

        for (int t = 0; t < b_frag.num_elements; t++)
        {
            b_frag.x[t] = wmma::__float_to_tf32(b_frag.x[t]);
        }

        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

        __syncthreads();
    }

    wmma::store_matrix_sync(&c_s[warpRow * WMMA_M][warpCol * WMMA_N], c_frag,
                            TC_TILE_N, wmma::mem_row_major);
    __syncthreads();

    for (int l = tid; l < TC_TILE_M * TC_TILE_N; l += TC_THREADS)
    {
        int r = l / TC_TILE_N;
        int cc = l % TC_TILE_N;

        int row = blockRow + r;
        int col = blockCol + cc;

        if (row < BT && col < OC)
        {
            float val = c_s[r][cc];

            if (bias != NULL)
            {
                val += bias[col];
            }

            out[(size_t)row * OC + col] = val;
        }
    }
}

// Launch kernel here
void matmul_forward(float* out, const float* inp, const float* weight, const float* bias,
                    int B, int T, int C, int OC) {
    int BT = B * T;

    dim3 block(TC_THREADS);
    dim3 grid(CEIL_DIV(OC, TC_TILE_N), CEIL_DIV(BT, TC_TILE_M));

    matmul_forward_kernel<<<grid, block>>>(out, inp, weight, bias, BT, C, OC);
    cudaGetLastError();
}

#endif // __MATMUL_KERNEL_CUH__
