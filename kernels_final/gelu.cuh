#ifndef GELU_KERNEL_CUH_
#define GELU_KERNEL_CUH_

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"

__device__ __forceinline__ float gelu_one(float x) {
    float cube = 0.044715f * x * x * x;
    return 0.5f * x * (1.0f + tanhf(sqrtf(2.0f / M_PI) * (x + cube)));
}

__global__ void gelu_forward_kernel(float* __restrict__ out, const float* __restrict__ inp, int N) {
    // op_19: each thread handles 4 floats with one 16-byte load and one 16-byte store
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;  // float4 index
    int N4 = N / 4;
    if (i4 < N4) {
        float4 x = reinterpret_cast<const float4*>(inp)[i4];
        float4 y = make_float4(gelu_one(x.x), gelu_one(x.y), gelu_one(x.z), gelu_one(x.w));
        reinterpret_cast<float4*>(out)[i4] = y;
    }
    // leftover elements when N not multiple of 4
    int tail = N4 * 4 + i4;
    if (i4 < N - N4 * 4) {
        out[tail] = gelu_one(inp[tail]);
    }
}

// Launch kernel here
void gelu_forward(float* out, const float* inp, int N) {
   const int block_size = 256;
   const int grid_size = CEIL_DIV(CEIL_DIV(N, 4), block_size);  // one thread per float4

   gelu_forward_kernel<<<grid_size, block_size>>>(out, inp, N);
   cudaGetLastError();
}

#endif // GELU_KERNEL_CUH_
