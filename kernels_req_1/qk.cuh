#ifndef __QK_CUH__
#define __QK_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"
#include <mma.h>

using namespace nvcuda;

#define QK_M 16
#define QK_N 16
#define QK_K 8
#define QK_WARP_SIZE 32

#define QK_WARP_M 2
#define QK_WARP_N 2

#define QK_BLOCK_M (QK_M * QK_WARP_M)
#define QK_BLOCK_N (QK_N * QK_WARP_N)
#define QK_BLOCK_K QK_K
#define QK_THREADS (QK_WARP_M * QK_WARP_N * QK_WARP_SIZE)


__global__ void qk_product_kernel(float* preatt, const float* q, const float* k, int B, int T, int NH, int HS) {

    int startIn = blockIdx.z * T * HS;
    int startOut = blockIdx.z * T * T;
    
    int warpId = threadIdx.x / QK_WARP_SIZE;
    int warpRow = warpId / QK_WARP_N;
    int warpCol = warpId % QK_WARP_N;

    int rowStart = blockIdx.y * QK_BLOCK_M;
    int colStart = blockIdx.x * QK_BLOCK_N;

    __shared__ __align__(32) float qs[QK_BLOCK_M][QK_BLOCK_K];
    __shared__ __align__(32) float ks[QK_BLOCK_N][QK_BLOCK_K];
    __shared__ __align__(32) float os[QK_BLOCK_M][QK_BLOCK_N];

    wmma::fragment<wmma::matrix_a, QK_M, QK_N, QK_K, wmma::precision::tf32, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, QK_M, QK_N, QK_K, wmma::precision::tf32, wmma::col_major> b_frag;
    wmma::fragment<wmma::accumulator, QK_M, QK_N, QK_K, float> acc;

    wmma::fill_fragment(acc, 0.0f);

    for (int k0 = 0; k0 < HS; k0 += QK_BLOCK_K) {
        // write into shared memory
        for (int l = threadIdx.x; l < QK_BLOCK_M * QK_BLOCK_K; l += QK_THREADS) {
            int r = l / QK_BLOCK_K;
            int c = l % QK_BLOCK_K;

            qs[r][c] = (
                rowStart + r < T && k0 + c < HS
            ) ? q[startIn + (rowStart + r) * HS + k0 + c]
            : 0.0f;
        }
        for (int l = threadIdx.x; l < QK_BLOCK_N * QK_BLOCK_K; l += QK_THREADS) {
            int r = l / QK_BLOCK_K;
            int c = l % QK_BLOCK_K;

            ks[r][c] = (
                colStart + r < T && k0 + c < HS
            ) ? k[startIn + (colStart + r) * HS + k0 + c]
            : 0.0f;
        }
        __syncthreads();
        
        // start TensorCore
        wmma::load_matrix_sync(a_frag, &qs[warpRow * QK_M][0], QK_BLOCK_K);
        wmma::load_matrix_sync(b_frag, &ks[warpCol * QK_N][0], QK_BLOCK_K);
        
        #pragma unroll
        for (int i = 0; i < a_frag.num_elements; i++) {
            a_frag.x[i] = wmma::__float_to_tf32(a_frag.x[i]);
        }
        #pragma unroll
        for (int i = 0; i < b_frag.num_elements; i++) {
            b_frag.x[i] = wmma::__float_to_tf32(b_frag.x[i]);
        }

        wmma::mma_sync(acc, a_frag, b_frag, acc);
        __syncthreads();
    }

    wmma::store_matrix_sync(&os[warpRow * QK_M][warpCol * QK_N], acc, QK_BLOCK_N, wmma::mem_row_major);
    __syncthreads();

    for (int l = threadIdx.x; l < QK_BLOCK_M * QK_BLOCK_N; l += QK_THREADS) {
        int r = l / QK_BLOCK_N;
        int c = l % QK_BLOCK_N;
        if (rowStart + r < T && colStart + c < T) {
            preatt[startOut + (rowStart + r) * T + colStart + c] = os[r][c];
        }
    }
}

// Launcher called from attention_forward
void qk_forward(float* preatt, const float* q, const float* k, int B, int T, int NH, int HS) {
    dim3 grid(CEIL_DIV(T, QK_BLOCK_N), CEIL_DIV(T, QK_BLOCK_M), B * NH);
    dim3 block(QK_THREADS);

    qk_product_kernel<<<grid, block>>>(preatt, q, k, B, T, NH, HS);
}

#endif // __QK_CUH__