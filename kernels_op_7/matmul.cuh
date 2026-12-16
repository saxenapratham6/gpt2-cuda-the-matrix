#ifndef __MATMUL_KERNEL_CUH__
#define __MATMUL_KERNEL_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"

#define MATMUL_BLOCK_DIM 16

// op_7: every tile parameter can be overwrote at build time
// sweep.slurm rebuilds and benchmarks a list of all these configs
#ifndef TILE_M
#define TILE_M 64       // output rows/tokens per block
#endif
#ifndef TILE_N
#define TILE_N 64       // output columns per block
#endif
#ifndef TILE_K
#define TILE_K 16      // K slice loaded into shared memory per step
#endif
#ifndef REG_M
#define REG_M 4        // output rows per thread
#endif
#ifndef REG_N
#define REG_N 4        // output columns per thread
#endif
 
// Computes out = inp @ weight^T + bias
//   inp:    [BT, C]   (BT = B * T, one row per token)
//   weight: [OC, C]   (stored transposed, row oc holds all the weights for output oc)
//   bias:   [OC]      (may be NULL, ex. for the final logits layer)
//   out:    [BT, OC]
__global__ void matmul_forward_kernel(float* __restrict__ out,
                                      const float* __restrict__ inp,
                                      const float* __restrict__ weight,
                                      const float* __restrict__ bias, int BT, int C, int OC) {

    __shared__ float inp_s[TILE_K][TILE_M];
    __shared__ float w_s[TILE_K][TILE_N];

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

        // op_19: each thread loads one float4 (4 floats) instead of 1 float
        // 64x16 tile = 256 float4s = one load per thread (256 threads)
        // stored transposed in shared memory
        // needs C % 4 == 0 and op_13's 16-byte alignment
        for (int l = tid; l < TILE_M * TILE_K / 4; l += numThreads) 
        {
            int r = l / (TILE_K / 4);
            int kk = (l % (TILE_K / 4)) * 4;

            int row = blockRow + r;
            int k = k0 + kk;

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (row < BT && k < C) 
            {
                v = *reinterpret_cast<const float4*>(&inp[(size_t)row * C + k]);
            }
            inp_s[kk + 0][r] = v.x;
            inp_s[kk + 1][r] = v.y;
            inp_s[kk + 2][r] = v.z;
            inp_s[kk + 3][r] = v.w;
        }

        for (int l = tid; l < TILE_N * TILE_K / 4; l += numThreads) 
        {
            int n = l / (TILE_K / 4);
            int kk = (l % (TILE_K / 4)) * 4;

            int col = blockCol + n;
            int k = k0 + kk;

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (col < OC && k < C) 
            {
                v = *reinterpret_cast<const float4*>(&weight[(size_t)col * C + k]);
            }
            w_s[kk + 0][n] = v.x;
            w_s[kk + 1][n] = v.y;
            w_s[kk + 2][n] = v.z;
            w_s[kk + 3][n] = v.w;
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
