#ifndef __ATTENTION_CUH__
#define __ATTENTION_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"
#include "softmax.cuh"

__global__ void permute_kernel(float* q, float* k, float* v, const float* inp, int B, int N, int NH, int d) {
    // Implement this

    // input dim: [B, T, 3, NH, d]
    // output dim: 3 * [B, NH, T, d]
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // flat output idx
    int total = B * N * NH * d;

    if (idx >= total) return;

    // convert flat output idx into multi-dim idx
    int j = idx % d;
    int t = (idx / d) % N;
    int h = (idx / (N * d)) % NH;
    int b = idx / (NH * N * d);

    int prefix = b * N * 3 * NH * d + t * 3 * NH * d;
    int suffix = h * d + j;

    q[idx] = inp[prefix + 0 * NH * d + suffix];
    k[idx] = inp[prefix + 1 * NH * d + suffix];
    v[idx] = inp[prefix + 2 * NH * d + suffix];
}


__global__ void unpermute_kernel(float* inp, float *out, int B, int N, int NH, int d) {
    // Implement this

    // input dim: [B, NH, T, d]
    // output dim: [B, T, NH, d]

    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // flat output idx
    int total = B * N * NH * d;

    if (idx >= total) return;

    // convert flat output idx into multi-dim idx
    int j = idx % d;
    int h = (idx / d) % NH;
    int t = (idx / (NH * d)) % N;
    int b = idx / (NH * N * d);

    out[idx] = inp[b * NH * N * d + h * N * d + t * d + j];
}


__global__ void qk_product_kernel(float* preatt, const float* q, const float* k, int B, int T, int NH, int HS) {
    // Q @ K^T
    // q, k, v: [B, NH, T, HS]
    // output: [B, NH, T, T]

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * NH * T * T) return;

    // output: [B * NH * T, T]
    int row = idx / T;
    int col = idx % T;
    int matrix_idx = row / T;

    float sum = 0.0f;
    for (int i = 0; i < HS; ++i) {
        sum += q[row * HS + i] * k[(matrix_idx * T + col) * HS + i];
    }
    preatt[idx] = sum;
}


__global__ void attn_matmul_kernel(float* out, const float* P, const float* V, int B, int T, int NH, int HS) {
    // P @ V
    // P: [B, NH, T, T]
    // V: [B, NH, T, HS]
    // output: [B, NH, T, HS]

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * NH * T * HS) return;

    int row = idx / HS;
    int col = idx % HS;
    int matrix_idx = row / T;

    float sum = 0.0f;
    for (int i = 0; i < T; ++i) {
        sum += P[row * T + i] * V[(matrix_idx * T + i) * HS + col];
    }
    out[idx] = sum;
}


// Launch all kernels related to attention here 
void attention_forward(float* out, float* qkvr, float* att, float* inp, int B, int T, int C, int NH) {
    // Implement this
    
    int HS = C / NH;
    int threads = 256;
    int elements = B * T * C;

    // permute and separate inp from (B, T, 3, NH, HS) to 3X (B, NH, T, HS)
    float *q, *k, *v;
    q = qkvr + 0 * elements;
    k = qkvr + 1 * elements;
    v = qkvr + 2 * elements;

    permute_kernel<<<CEIL_DIV(elements, threads), threads>>>(q, k, v, inp, B, T, NH, HS);

    // Q @ K^T
    qk_product_kernel<<<CEIL_DIV(B * NH * T * T, threads), threads>>>(inp, q, k, B, T, NH, HS);

    // Softmax
    float scale = 1.0 / sqrtf(HS);
    softmax_forward_kernel<<<CEIL_DIV(B * NH * T, threads), threads>>>(att, scale, inp, B * NH, T);

    // P @ V
    attn_matmul_kernel<<<CEIL_DIV(elements, threads), threads>>>(inp, att, v, B, T, NH, HS);

    // unpermute from [B, NH, T, HS] to [B, T, NH, HS]
    unpermute_kernel<<<CEIL_DIV(elements, threads), threads>>>(inp, out, B, T, NH, HS);
}

#endif // __ATTENTION_CUH__