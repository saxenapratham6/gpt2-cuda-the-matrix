#ifndef __QK_CUH__
#define __QK_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"


#define QK_TB 64
#define QK_U  8
#define QK_S  (QK_TB / QK_U)


__global__ void qk_product_kernel(
    float* preatt, const float* q, const float* k, 
    int B, int T, int NH, int HS
) {
    int start_out = blockIdx.z * T * T;
    int start_in = blockIdx.z * T * HS;
    __shared__ float tile[QK_S][QK_U];

    int row = blockIdx.y * QK_TB + threadIdx.x;
    int col0 = blockIdx.x * QK_U;
    float accum[QK_U] = {};

    int tile_row = threadIdx.x / QK_S;
    int tile_col = threadIdx.x % QK_S;
    for (int s = 0; s < HS; s += QK_S) {
        tile[tile_col][tile_row] = (
            col0 + tile_row < T && s + tile_col < HS
        ) ? k[start_in + (col0 + tile_row) * HS + s + tile_col] 
        : 0.0f;
        __syncthreads();
        
        #pragma unroll
        for (int i = 0; i < QK_S; ++i) {
            float q_val = (row < T && s + i < HS) ? q[start_in + row * HS + s + i] : 0.0f;
            #pragma unroll
            for (int j = 0; j < QK_U; ++j) {
                accum[j] += q_val * tile[i][j];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < QK_U; ++i) {
        if (row < T && col0 + i < T) {
            preatt[start_out + row * T + col0 + i] = accum[i];
        }
    }
}



// Launcher called from attention_forward
void qk_forward(float* preatt, const float* q, const float* k, int B, int T, int NH, int HS) {

    dim3 grid(CEIL_DIV(T, QK_U), CEIL_DIV(T, QK_TB), B * NH);
    dim3 block(QK_TB);

    qk_product_kernel<<<grid, block>>>(preatt, q, k, B, T, NH, HS);
}

#endif // __QK_CUH__