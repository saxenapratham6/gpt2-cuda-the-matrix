#ifndef __MATMUL_KERNEL_CUH__
#define __MATMUL_KERNEL_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"

#define MATMUL_BLOCK_DIM 16

// Computes out = inp @ weight^T + bias
//   inp:    [BT, C]   (BT = B * T, one row per token)
//   weight: [OC, C]   (stored transposed, row oc holds all the weights for output oc)
//   bias:   [OC]      (may be NULL, ex. for the final logits layer)
//   out:    [BT, OC]
__global__ void matmul_forward_kernel(float* out, const float* inp, const float* weight,
                                      const float* bias, int BT, int C, int OC) {
    // Added BT parameter so row bounds can be checked
                                        
    int oc = blockIdx.x * blockDim.x + threadIdx.x;
    int bt = blockIdx.y * blockDim.y + threadIdx.y;

    // Bound check here
    if (bt >= BT || oc >= OC) return;

    // Locating beginning of each row via row major behavior
    const float* inp_row = inp + (size_t)bt * C;
    const float* weight_row = weight + (size_t)oc * C;

    float sum = 0.0f;
    for (int c = 0; c < C; ++c) {
        sum += inp_row[c] * weight_row[c];
    }

    // Bias addition if applicable
    if (bias != NULL) {
        sum += bias[oc];
    }

    out[(size_t)bt * OC + oc] = sum;
}

// Launch kernel here
void matmul_forward(float* out, const float* inp, const float* weight, const float* bias,
                    int B, int T, int C, int OC) {
    int BT = B * T;

    dim3 block(MATMUL_BLOCK_DIM, MATMUL_BLOCK_DIM);
    dim3 grid(CEIL_DIV(OC, MATMUL_BLOCK_DIM), CEIL_DIV(BT, MATMUL_BLOCK_DIM));

    matmul_forward_kernel<<<grid, block>>>(out, inp, weight, bias, BT, C, OC);
    cudaGetLastError();
}

#endif // __MATMUL_KERNEL_CUH__
