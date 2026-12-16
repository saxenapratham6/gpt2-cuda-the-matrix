#ifndef RESIDUAL_KERNEL_CUH_
#define RESIDUAL_KERNEL_CUH_

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"

__global__ void residual_forward_kernel(float* __restrict__ out, 
                                        const float* __restrict__ inp1, 
                                        const float* __restrict__ inp2, int N) {
    // op_19: each thread handles 4 floats with one 16-byte load per input and one 16-byte store.
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;  // index in float4 units
    int N4 = N / 4;
    if (i4 < N4) {
        float4 a = reinterpret_cast<const float4*>(inp1)[i4];
        float4 b = reinterpret_cast<const float4*>(inp2)[i4];
        float4 c = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        reinterpret_cast<float4*>(out)[i4] = c;
    }
    // leftover elements when N not multiple of 4
    int tail = N4 * 4 + i4;
    if (i4 < N - N4 * 4) {
        out[tail] = inp1[tail] + inp2[tail];
    }
}

// Launch kernel here
void residual_forward(float* out, float* inp1, float* inp2, int N) {
    const int block_size = 256;
    const int grid_size = CEIL_DIV(CEIL_DIV(N, 4), block_size);

    residual_forward_kernel<<<grid_size, block_size>>>(out, inp1, inp2, N);
    cudaGetLastError();
}

#endif // RESIDUAL_KERNEL_CUH_