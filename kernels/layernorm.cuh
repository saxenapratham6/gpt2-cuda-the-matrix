#ifndef __LAYERNORM_KERNEL_CUH__
#define __LAYERNORM_KERNEL_CUH__

#include <cuda_runtime.h>
#include <math.h>
#include <float.h>
#include "../utils/cuda_utils.cuh"

__global__ void layernorm_forward_kernel(float* out, float* mean, float* rstd, const float* inp, const float* weight,
                                         const float* bias, int B, int T, int C) {
    // Implement this
    // Layernorm Formula = ((x - mean) / sqrt(std^2 - Error)) * weight + bias)
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    int t = blockIdx.x * blockDim.x + threadIdx.x;

    if(b < B && t < T){
        // Calculating the mean across C channels
        float sum = 0.0f;
        for(int c = 0; c < C; c++){
            sum += inp[b * T * C + t * C + c];
        }
        float m = sum / C;

        // Calculate the std dev across C channels
        sum = 0.0f;
        for(int c = 0; c < C; c++){
            float diff = inp[b * T * C + t * C + c] - m;
            sum += diff * diff;
        }

        // Calculating the denominator of layernorm formula
        float s = rsqrtf(sum / C + 1e-5f);

        // Calculating layernorm value for each of the C channels and adding it to out[]
        for(int c = 0; c < C; c++){
            float n = s * (inp[b * T * C + t * C + c] - m);
            out[b * T * C + t * C + c] = n * weight[c] + bias[c];
        }
    }
}

// Launch kernel here
void layernorm_forward(float* out, float* mean, float* rstd, float* inp, float* weight, float* bias,
                       int B, int T, int C) {
    // Implement this
    // Taking one thread per token
    dim3 block_size(256, 1, 1);
    dim3 grid_size(ceil(T/256.0), B, 1);

    layernorm_forward_kernel<<<grid_size, block_size>>>(out, mean, rstd, inp, weight, bias, B, T, C);
    cudaGetLastError();
    
}

#endif // __LAYERNORM_KERNEL_CUH__