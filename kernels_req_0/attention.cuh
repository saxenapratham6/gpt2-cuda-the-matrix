#ifndef __ATTENTION_CUH__
#define __ATTENTION_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"
#include "softmax.cuh"
#include "qk.cuh"
#include "pv.cuh"

__global__ void permute_kernel(float* q, float* k, float* v, const float* inp, int B, int N, int NH, int d) {
    // input dim: [B, T, 3, NH, d]
    // output dim: 3 * [B, NH, T, d]
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * N * NH * d;
    if (idx >= total) return;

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
    // input dim: [B, NH, T, d]
    // output dim: [B, T, NH, d]
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * N * NH * d;
    if (idx >= total) return;

    int j = idx % d;
    int h = (idx / d) % NH;
    int t = (idx / (NH * d)) % N;
    int b = idx / (NH * N * d);

    out[idx] = inp[b * NH * N * d + h * N * d + t * d + j];
}

// Q·Kᵀ lives in qk.cuh, P·V lives in pv.cuh
void attention_forward(float* out, float* qkvr, float* att, float* inp, int B, int T, int C, int NH) {
    int HS = C / NH;
    int threads = 256;
    int elements = B * T * C;

    float *q = qkvr + 0 * elements;
    float *k = qkvr + 1 * elements;
    float *v = qkvr + 2 * elements;

    // (B, T, 3, NH, HS) -> 3x (B, NH, T, HS)
    permute_kernel<<<CEIL_DIV(elements, threads), threads>>>(q, k, v, inp, B, T, NH, HS);

    // Q @ K^T  -> preatt stored in inp
    qk_forward(inp, q, k, B, T, NH, HS);

    // Softmax (applies 1/sqrt(HS) scale + causal mask)
    float scale = 1.0 / sqrtf(HS);
    softmax_forward_kernel<<<CEIL_DIV(B * NH * T, threads), threads>>>(att, scale, inp, B * NH, T);

    // P @ V  -> stored in inp
    pv_forward(inp, att, v, B, T, NH, HS);

    // (B, NH, T, HS) -> (B, T, NH, HS)
    unpermute_kernel<<<CEIL_DIV(elements, threads), threads>>>(inp, out, B, T, NH, HS);
}

#endif // __ATTENTION_CUH__