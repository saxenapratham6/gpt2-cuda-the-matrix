#ifndef __ATTENTION_CUH__
#define __ATTENTION_CUH__

#include <cuda_runtime.h>
#include <math.h>
#include <float.h>
#include "../utils/cuda_utils.cuh"

#define WARP_SIZE 32
#define BLOCK_SIZE 128
#define N_WARP (BLOCK_SIZE / WARP_SIZE)

#define HEAD_DIM 64
#define RQ 32
#define RKV 32

#define N_ROW_OF_WARP (RQ / N_WARP)
#define N_LANE_OF_ROW (WARP_SIZE / N_ROW_OF_WARP)
#define ELE_PER_LANE (HEAD_DIM / N_LANE_OF_ROW)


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


__global__ void unpermute_kernel(float* inp, float* out, int B, int N, int NH, int d) {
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


__global__ void flash_attention_forward(
    float* out, float* q, float* k, float* v,
    int T, int NH
) {
    __shared__ float Qs[RQ][HEAD_DIM];
    __shared__ float Ks[RKV][HEAD_DIM];
    __shared__ float Vs[RKV][HEAD_DIM];
    __shared__ float Ps[N_WARP][N_ROW_OF_WARP][RKV];

    int tid = threadIdx.x;
    int b = blockIdx.z;
    int nh = blockIdx.y;

    int warpId = tid / WARP_SIZE;
    int warpRow = warpId * N_ROW_OF_WARP;

    int laneId = tid % WARP_SIZE;
    int laneRow = warpRow + laneId / N_LANE_OF_ROW;
    int laneIdxOfRow = laneId % N_LANE_OF_ROW;

    int tq = blockIdx.x * RQ + laneRow;

    // load Q [B, NH, T, HS] tile into Qs [RQ, HS]
    float scale = 1.0f / sqrtf((float)HEAD_DIM);
    int offset = b * NH * T * HEAD_DIM + nh * T * HEAD_DIM;
    for (int i = tid; i < RQ * HEAD_DIM; i += BLOCK_SIZE) {
        int r = i / HEAD_DIM;
        int c = i % HEAD_DIM;
        int t = blockIdx.x * RQ + r;
        Qs[r][c] = (t < T) ? q[offset + t * HEAD_DIM + c] * scale : 0.0f;
    }
    __syncthreads();

    float m = -FLT_MAX;
    float l = 0.0f;
    float o[ELE_PER_LANE] = {0.0f};
    for (int tile = 0; tile <= blockIdx.x; tile++) {
        // load K, V [B, NH, T, HS] tile into Ks, Vs [RKV, HS]
        int kvStart = tile * RKV;
        for (int i = tid; i < RKV * HEAD_DIM; i += BLOCK_SIZE) {
            int r = i / HEAD_DIM;
            int c = i % HEAD_DIM;
            int t = kvStart + r;
            Ks[r][c] = (t < T) ? k[offset + t * HEAD_DIM + c] : 0.0f;
            Vs[r][c] = (t < T) ? v[offset + t * HEAD_DIM + c] : 0.0f;
        }
        __syncthreads();
        
        // calc S := QK^T
        float s[RKV / N_LANE_OF_ROW];
        for (int i = 0; i < RKV / N_LANE_OF_ROW; i++) {
            int n = laneIdxOfRow * (RKV / N_LANE_OF_ROW) + i;
            int tk = kvStart + n;
            float acc = 0.0f;
            for (int j = 0; j < HEAD_DIM; j++) {
                acc += Qs[laneRow][j] * Ks[n][j];
            }
            s[i] = (tq >= tk) ? acc : -INFINITY;
        }
        
        // running softmax
        float rowMax = s[0];
        for (int i = 1; i < RKV / N_LANE_OF_ROW; i++) {
            rowMax = fmaxf(rowMax, s[i]);
        }
        for (int off = N_LANE_OF_ROW / 2; off > 0; off /= 2) {
            rowMax = fmaxf(rowMax, __shfl_xor_sync(0xffffffff, rowMax, off));
        }
        float m_new = fmaxf(rowMax, m);

        float alpha = expf(m - m_new);
        float rowSum = 0.0f;
        for (int i = 0; i < RKV / N_LANE_OF_ROW; i++) {
            s[i] = expf(s[i] - m_new);
            rowSum += s[i];
        }
        for (int off = N_LANE_OF_ROW / 2; off > 0; off /= 2) {
            rowSum += __shfl_xor_sync(0xffffffff, rowSum, off);
        }

        // write P := softmax(QK^T)
        for (int i = 0; i < RKV / N_LANE_OF_ROW; i++) {
            int n = laneIdxOfRow * (RKV / N_LANE_OF_ROW) + i;
            Ps[warpId][laneRow - warpRow][n] = s[i];
        }
        __syncwarp();

        // calc PV
        for (int i = 0; i < ELE_PER_LANE; i++) {
            int n = laneIdxOfRow * ELE_PER_LANE + i;
            float acc = 0.0f;
            for (int d = 0; d < RKV; d++) {
                acc += Ps[warpId][laneRow - warpRow][d] * Vs[d][n];
            }
            o[i] = o[i] * alpha + acc;
        }
        
        // update l and m
        l = l * alpha + rowSum;
        m = m_new;

        __syncthreads();
    }
    
    if (tq < T) {
        for (int i = 0; i < ELE_PER_LANE; i++) {
            int n = laneIdxOfRow * ELE_PER_LANE + i;
            out[offset + tq * HEAD_DIM + n] = o[i] / l;
        }
    }
}


// // Launch all kernels related to attention here 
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

    dim3 grid(CEIL_DIV(T, RQ), NH, B);
    dim3 block(BLOCK_SIZE);
    flash_attention_forward<<<grid, block>>>(inp, q, k, v, T, NH);

    // unpermute from [B, NH, T, HS] to [B, T, NH, HS]
    unpermute_kernel<<<CEIL_DIV(elements, threads), threads>>>(inp, out, B, T, NH, HS);
}

#endif // __ATTENTION_CUH__