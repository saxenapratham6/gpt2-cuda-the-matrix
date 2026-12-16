#ifndef __MATMUL_KERNEL_CUH__
#define __MATMUL_KERNEL_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"

#define MATMUL_BLOCK_DIM 16

#define TILE_M 64
#define TILE_N 64
#define TILE_K 16

#define REG_M 4
#define REG_N 4

#define NUM_SM  84  // # of SMs for A40
#define SPLIT_K 8
 

// Computes out = inp @ weight^T + bias
//   inp:    [BT, C]   (BT = B * T, one row per token)
//   weight: [OC, C]   (stored transposed, row oc holds all the weights for output oc)
//   bias:   [OC]      (may be NULL, ex. for the final logits layer)
//   out:    [BT, OC]
__global__ void matmul_forward_kernel(float* out, const float* inp, const float* weight,
                                      const float* bias, int BT, int C, int OC) {

    __shared__ float inp_s[TILE_K][TILE_M];
    __shared__ float w_s[TILE_K][TILE_N];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
                                        
    int tid = ty * blockDim.x + tx;
    int numThreads = blockDim.x * blockDim.y;

    int blockRow = blockIdx.y * TILE_M;
    int blockCol = blockIdx.x * TILE_N;

    int splitKStart = blockIdx.z * (C / gridDim.z);
    int splitKEnd = (blockIdx.z + 1) * (C / gridDim.z) - 1;

    float acc[REG_M][REG_N];

    for (int i = 0; i < REG_M; i++) {
        for (int j = 0; j < REG_N; j++)
            acc[i][j] = 0.0f;
    }

    for (int k0 = splitKStart; k0 <= splitKEnd; k0 += TILE_K) {
        for (int l = tid; l < TILE_M * TILE_K; l += numThreads) {
            int r = l / TILE_K;
            int kk = l % TILE_K;

            int row = blockRow + r;
            int k = k0 + kk;

            if (row < BT && k < C) {
                inp_s[kk][r] = inp[(size_t)row * C + k];
            } else {
                inp_s[kk][r] = 0.0f;
            }
        }

        for (int l = tid; l < TILE_N * TILE_K; l += numThreads) {
            int n = l / TILE_K;
            int kk = l % TILE_K;

            int col = blockCol + n;
            int k = k0 + kk;

            if (col < OC && k < C) {
                w_s[kk][n] = weight[(size_t)col * C + k];
            } else {
                w_s[kk][n] = 0.0f;
            }
        }

        __syncthreads();

        for (int kk = 0; kk < TILE_K; kk++) {
            float a_reg[REG_M];
            float b_reg[REG_N];

            for (int i = 0; i < REG_M; i++)
                a_reg[i] = inp_s[kk][ty + i * (TILE_M/REG_M)];

            for (int j = 0; j < REG_N; j++)
                b_reg[j] = w_s[kk][tx + j * (TILE_N/REG_N)];

            for (int i = 0; i < REG_M; i++) {
                for (int j = 0; j < REG_N; j++)
                    acc[i][j] += a_reg[i] * b_reg[j];
            }
        }

        __syncthreads();
    }

    for (int i = 0; i < REG_M; i++) {
        int row = blockRow + ty + i * (TILE_M/REG_M);
        if (row < BT) {  
            for (int j = 0; j < REG_N; j++) {
                int col = blockCol + tx + j * (TILE_N/REG_N);
                if (col < OC) {
                    float val = acc[i][j];
                    if (bias != NULL && blockIdx.z == 0)
                        val += bias[col];
                    if (gridDim.z > 1) {
                        atomicAdd(&out[(size_t)row * OC + col], val);
                    } else {
                        out[(size_t)row * OC + col] = val;
                    }
                }
            }
        }
    }
}

// Launch kernel here
void matmul_forward(float* out, const float* inp, const float* weight, const float* bias,
                    int B, int T, int C, int OC) {
    int BT = B * T;

    int numBlocks = CEIL_DIV(BT, TILE_M) * CEIL_DIV(OC, TILE_N);
    int splitK = (numBlocks < NUM_SM && C % (SPLIT_K * TILE_K) == 0) ? SPLIT_K : 1;

    if (splitK > 1)
        cudaMemset(out, 0, (size_t)BT * OC * sizeof(float));

    dim3 block(TILE_N / REG_N, TILE_M / REG_M);
    dim3 grid(CEIL_DIV(OC, TILE_N), CEIL_DIV(BT, TILE_M), splitK);

    matmul_forward_kernel<<<grid, block>>>(out, inp, weight, bias, BT, C, OC);
    cudaGetLastError();
}

#endif // __MATMUL_KERNEL_CUH__
