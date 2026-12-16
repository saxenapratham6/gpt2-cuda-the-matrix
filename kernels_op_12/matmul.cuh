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

// op_12: pad each shared-memory row so a warp's transposed stores spread across all 32 banks.
// The loader writes inp_s[kk][r] with kk = 0..15 and two r values per warp, so the bank is
// (kk * (64 + SMEM_PAD) + r) % 32. PAD=0 -> 2 banks (16-way conflict), PAD=1 -> 2-way,
// PAD=2 -> 2*kk + r covers all 32 banks (conflict-free). Sweep with kernels_op_12/pad_sweep.sh.
#ifndef SMEM_PAD
#define SMEM_PAD 2
#endif
 
// Computes out = inp @ weight^T + bias
//   inp:    [BT, C]   (BT = B * T, one row per token)
//   weight: [OC, C]   (stored transposed, row oc holds all the weights for output oc)
//   bias:   [OC]      (may be NULL, ex. for the final logits layer)
//   out:    [BT, OC]
__global__ void matmul_forward_kernel(float* out, const float* inp, const float* weight,
                                      const float* bias, int BT, int C, int OC) {

    __shared__ float inp_s[TILE_K][TILE_M + SMEM_PAD];
    __shared__ float w_s[TILE_K][TILE_N + SMEM_PAD];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
                                        
    int tid = ty * blockDim.x + tx;
    int numThreads = blockDim.x * blockDim.y;

    int blockRow = blockIdx.y * TILE_M;
    int blockCol = blockIdx.x * TILE_N;

    float acc[REG_M][REG_N];
    for (int i = 0; i < REG_M; i++) 
    {
        for (int j = 0; j < REG_N; j++) 
        {
            acc[i][j] = 0.0f;
        }
    }

    for (int k0 = 0; k0 < C; k0 += TILE_K) 
    {

        for (int l = tid; l < TILE_M * TILE_K; l += numThreads) 
        {
            int r = l / TILE_K;
            int kk = l % TILE_K;

            int row = blockRow + r;
            int k = k0 + kk;

            if (row < BT && k < C) 
            {
                inp_s[kk][r] = inp[(size_t)row * C + k];

            } else 
            {
                inp_s[kk][r] = 0.0f;
            }
        }

        for (int l = tid; l < TILE_N * TILE_K; l += numThreads) 
        {
            int n = l / TILE_K;
            int kk = l % TILE_K;

            int col = blockCol + n;
            int k = k0 + kk;

            if (col < OC && k < C) 
            {
                w_s[kk][n] = weight[(size_t)col * C + k];
            } else 
            {
                w_s[kk][n] = 0.0f;
            }
        }

        __syncthreads();

        for (int kk = 0; kk < TILE_K; kk++) 
        {
            float a_reg[REG_M];
            float b_reg[REG_N];

            for (int i = 0; i < REG_M; i++) 
            {
                a_reg[i] = inp_s[kk][ty + i * (TILE_M/REG_M)];
            }

            for (int j = 0; j < REG_N; j++) 
            {
                b_reg[j] = w_s[kk][tx + j * (TILE_N/REG_N)];
            }

            for (int i = 0; i < REG_M; i++) 
            {
                for (int j = 0; j < REG_N; j++) 
                {
                    acc[i][j] += a_reg[i] * b_reg[j];
                }
            }
        }

        __syncthreads();
    }

    for (int i = 0; i < REG_M; i++) 
    {
        int row = blockRow + ty + i * (TILE_M/REG_M);

        if (row >= BT)
        { 
           continue;
        }
 
        for (int j = 0; j < REG_N; j++) 
        {
            int col = blockCol + tx + j * (TILE_N/REG_N);

            if (col >= OC)
            {
                continue;
            }
 
            float val = acc[i][j];

            if (bias != NULL) 
            {
                val += bias[col];
            }

            out[(size_t)row * OC + col] = val;
        }
    }
}

// Launch kernel here
void matmul_forward(float* out, const float* inp, const float* weight, const float* bias,
                    int B, int T, int C, int OC) {
    int BT = B * T;

    dim3 block(TILE_N / REG_N, TILE_M / REG_M);
    dim3 grid(CEIL_DIV(OC, TILE_N), CEIL_DIV(BT, TILE_M));

    matmul_forward_kernel<<<grid, block>>>(out, inp, weight, bias, BT, C, OC);
    cudaGetLastError();
}

#endif // __MATMUL_KERNEL_CUH__
