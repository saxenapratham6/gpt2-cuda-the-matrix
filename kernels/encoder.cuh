#ifndef ENCODER_FORWARD_KERNEL_CUH
#define ENCODER_FORWARD_KERNEL_CUH

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"

__global__ void encoder_forward_kernel(float* out, const int* inp, const float* wte, const float* wpe,
                                       int B, int T, int C) {
    // Implement this

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    int N = B * T * C;
    if (idx < N)
    {
       int bt = idx / C;
       int t  = bt % T;
       int c  = idx % C;

       int token = inp[bt];
       out[idx] = wte[token * C + c] + wpe[t * C + c];
    }

}

// Launch kernel here
void encoder_forward(float* out, const int* inp, const float* wte, const float* wpe, int B, int T, int C) {
    // Implement this

    const int N = B * T * C;
    const int block_size = 256;

    const int grid_size = (N + block_size - 1) / block_size;
   
    encoder_forward_kernel<<<grid_size, block_size>>>(out, inp, wte, wpe, B, T, C);
    cudaGetLastError();
}


#endif // ENCODER_FORWARD_KERNEL_CUH
