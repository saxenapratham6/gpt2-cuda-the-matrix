#ifndef __SOFTMAX_KERNEL_CUH__
#define __SOFTMAX_KERNEL_CUH__

#include <cuda_runtime.h>
#include <math.h>
#include <float.h>
#include "../utils/cuda_utils.cuh"

__global__ void softmax_forward_kernel(float* out, float inv_temperature, const float* inp, int N, int T) {
    // Implement this
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= N * T) return;

    int own_pos = idx % T;
    const float* x = inp + idx * T;

    // obtain max row element for normalization
    float maxval = -FLT_MAX;
    for (int i = 0; i <= own_pos; ++i) {
        maxval = fmaxf(maxval, x[i]);
    }

    // obtain nominator and calc donominator 
    float sumval = 0.0f;
    for (int i = 0; i <= own_pos; ++i) {
        float ev = expf(inv_temperature * (x[i] - maxval));
        sumval += ev;
        out[idx * T + i] = ev;
    }

    float norm = 1.0f / sumval;
    for (int i = 0; i <= own_pos; ++i) {
        out[idx * T + i] *= norm;
    }

    // fill the upper-triangular 0 mask
    for (int i = own_pos + 1; i < T; ++i) {
        out[idx * T + i] = 0.0f;
    }
}

#endif // __SOFTMAX_KERNEL_CUH__