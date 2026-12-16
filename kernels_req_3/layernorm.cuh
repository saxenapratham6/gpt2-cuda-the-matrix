#ifndef __LAYERNORM_KERNEL_CUH__
#define __LAYERNORM_KERNEL_CUH__

#include <cuda_runtime.h>
#include <math.h>
#include <float.h>
#include "../utils/cuda_utils.cuh"

__global__ void layernorm_forward_kernel(float* out, float* mean, float* rstd, const float* inp, const float* weight,
                                         const float* bias, int B, int T, int C) {
    // Layernorm Formula = ((x - mean) / sqrt(std^2 - Error)) * weight + bias)
    // 1 Block exclusively processes 1 Token (Row)
    int idx = blockIdx.x; 
    if (idx >= B * T) return;

    int tx = threadIdx.x; 
    const float* x = inp + idx * C;
    float* y = out + idx * C;

    __shared__ float sdata[256];

    // Parallel Sum for Mean
    float local_sum = 0.0f;
    for (int c = tx; c < C; c += blockDim.x) {
        local_sum += x[c];
    }
    sdata[tx] = local_sum;
    __syncthreads();

    // Tree reduction for the sum
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tx < s) sdata[tx] += sdata[tx + s];
        __syncthreads();
    }
    
    float m = sdata[0] / C;

    
    if (tx == 0 && mean != nullptr) {
        mean[idx] = m;
    }
    __syncthreads();

    // Parallel Sum of Squares for Variance
    float local_var_sum = 0.0f;
    for (int c = tx; c < C; c += blockDim.x) {
        float diff = x[c] - m;
        local_var_sum += diff * diff;
    }
    sdata[tx] = local_var_sum;
    __syncthreads();

    // Tree reduction for the variance sum
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tx < s) sdata[tx] += sdata[tx + s];
        __syncthreads();
    }

    // Calculate the reciprocal standard deviation (rstd)
    float s_rstd = rsqrtf((sdata[0] / C) + 1e-5f);
    
    if (tx == 0 && rstd != nullptr) {
        rstd[idx] = s_rstd;
    }

    // Normalize & Apply Weights/Bias
    for (int c = tx; c < C; c += blockDim.x) {
        float n = s_rstd * (x[c] - m);
        y[c] = n * weight[c] + bias[c];
    }
}

// Launch kernel here
void layernorm_forward(float* out, float* mean, float* rstd, float* inp, float* weight, float* bias,
                       int B, int T, int C) {
    // Implement this
    // Taking one thread per token
    dim3 block_size(256, 1, 1);
    dim3 grid_size(B * T, 1, 1);

    layernorm_forward_kernel<<<grid_size, block_size>>>(out, mean, rstd, inp, weight, bias, B, T, C);
    cudaGetLastError();
    
}

#endif // __LAYERNORM_KERNEL_CUH__