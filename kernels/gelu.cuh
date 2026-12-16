#ifndef GELU_KERNEL_CUH_
#define GELU_KERNEL_CUH_

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"

__global__ void gelu_forward_kernel(float* out, const float* inp, int N) {
   int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N)  {       
       float x = inp[i];
       float cube = 0.044715f * x * x * x;
       out[i] = 0.5f * x * (1.0f + tanhf(sqrtf(2.0f / M_PI) * (x + cube)));
    }
}

// Launch kernel here
void gelu_forward(float* out, const float* inp, int N) {
   const int block_size = 256;
   const int grid_size = (N + block_size - 1) / block_size;
   
   gelu_forward_kernel<<<grid_size, block_size>>>(out, inp, N);
   cudaGetLastError();
}

#endif // GELU_KERNEL_CUH_
