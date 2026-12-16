#ifndef RESIDUAL_KERNEL_CUH_
#define RESIDUAL_KERNEL_CUH_

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"

__global__ void residual_forward_kernel(float* __restrict__ out, 
                                        const float* __restrict__ inp1, 
                                        const float* __restrict__ inp2, int N) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if(index < N){
        out[index] = inp1[index] + inp2[index];
    }
}

// Launch kernel here
void residual_forward(float* out, float* inp1, float* inp2, int N) {
    const int block_size = 256;
    const int grid_size = (N + block_size - 1) / block_size;

    residual_forward_kernel<<<grid_size, block_size>>>(out, inp1, inp2, N);
    cudaGetLastError();
}

#endif // RESIDUAL_KERNEL_CUH_