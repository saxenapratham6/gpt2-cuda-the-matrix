#ifndef __SOFTMAX_KERNEL_CUH__
#define __SOFTMAX_KERNEL_CUH__

#include <cuda_runtime.h>
#include <math.h>
#include <float.h>
#include "../utils/cuda_utils.cuh"

__global__ void softmax_forward_kernel(float* out, float inv_temperature, const float* inp, int N, int T) {
    // 1 Block = 1 Row mapping. Each block exclusively processes one row of the attention matrix.
    int row = blockIdx.x;
    if (row >= N * T) return;

    int tx = threadIdx.x;
    int own_pos = row % T; // own_pos is the diagonal boundary.
    
    const float* x = inp + row * T;
    float* y = out + row * T;

    __shared__ float sdata[256];

    // Find the Maximum Value in the Row
    float maxval = -FLT_MAX;
    
    // If row length (T) is 1024 and block size is 256, 
    // each thread sequentially processes 4 elements and finds its own local maximum.
    for (int i = tx; i <= own_pos; i += blockDim.x) {
        maxval = fmaxf(maxval, x[i]);
    }
    sdata[tx] = maxval;
    __syncthreads();

    // Parallel Tree Reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tx < s){
            sdata[tx] = fmaxf(sdata[tx], sdata[tx + s]);
        }
        __syncthreads();
    }
    
    // Thread 0 calculated the absolute max. Reading it to a local variable 
    // implicitly broadcasts it to all threads in the block.
    float row_max = sdata[0];
    __syncthreads();

    // Compute Exponentials and Sum
    float sumval = 0.0f;
    for (int i = tx; i <= own_pos; i += blockDim.x) {
        float val = expf(inv_temperature * (x[i] - row_max));
        
        y[i] = val;
        sumval += val;
    }
    sdata[tx] = sumval;
    __syncthreads();

    // Parallel Tree Reduction (Summation)
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tx < s){
            sdata[tx] += sdata[tx + s];
        }
        __syncthreads();
    }
    
    float norm = 1.0f / sdata[0];

    // Normalize & Apply Causal Mask    
    for (int i = tx; i <= own_pos; i += blockDim.x) {
        y[i] *= norm;
    }
    
    for (int i = own_pos + 1 + tx; i < T; i += blockDim.x) {
        y[i] = 0.0f;
    }
}

#endif // __SOFTMAX_KERNEL_CUH__