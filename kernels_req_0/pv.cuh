#ifndef __PV_CUH__
#define __PV_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"

#define PV_BM 64                        // output rows (tokens) per block
#define PV_BN 64                        // output cols (head dims) per block
#define PV_BK 16                        // tokens of K loaded per step, K is inner dimension of the two matrices
#define PV_TM 4                         // output rows per thread
#define PV_TN 4                         // output cols per thread
#define PV_TY (PV_BM / PV_TM)           // 16 thread rows
#define PV_TX (PV_BN / PV_TN)           // 16 thread cols
#define PV_THREADS (PV_TY * PV_TX)      // 256 threads per block

// P @ V
// P: [B, NH, T, T]
// V: [B, NH, T, HS]
// output: [B, NH, T, HS]

// req_0: joint shared-memory and register tiling
//   P: [B, NH, T, T]   V: [B, NH, T, HS]   out: [B, NH, T, HS]
//   Per head: out[T x HS] = P[T x T] * V[T x HS]
__global__ void __launch_bounds__(PV_THREADS)
pv_regtile_kernel(float* out, const float* P, const float* V, int T, int HS) {
    __shared__ float Ps[PV_BM][PV_BK];
    __shared__ float Vs[PV_BK][PV_BN];

    // this block's head, find all its corresponding starting points in the P, V, and output arrays
    const int currHead = blockIdx.z;
    const float* blockP = P + (size_t)currHead * T * T;
    const float* blockV = V + (size_t)currHead * T * HS;
    float* headOut = out + (size_t)currHead * T * HS;

    // this thread's spot in the 16x16 grid of threads within the block
    const int tid = threadIdx.x;
    const int tx = tid % PV_TX;
    const int ty = tid / PV_TX;

    // this block's 64x64 output tile
    const int tileRow0 = blockIdx.y * PV_BM;
    const int tileCol0 = blockIdx.x * PV_BN;

    // store each thread's 16 output elements in a register
    float acc[PV_TM][PV_TN] = {};        

    for (int gk0 = 0; gk0 < T; gk0 += PV_BK) { // gk0 = first source token of this step
        // load Ps tile: 64x16, 4 values per thread
        for (int l = 0; l < (PV_BM * PV_BK) / PV_THREADS; ++l) { // l = load index, which load are we on
            int i = tid + l * PV_THREADS;
            int r = i / PV_BK;
            int c = i % PV_BK;
            int gr = tileRow0 + r;
            int gk = gk0 + c;
            Ps[r][c] = (gr < T && gk < T) ? blockP[(size_t)gr * T + gk] : 0.0f;
        }
        // load Vs tile: 16x64, 4 values per thread
        for (int l = 0; l < (PV_BK * PV_BN) / PV_THREADS; ++l) {
            int i = tid + l * PV_THREADS;
            int r = i / PV_BN;
            int c = i % PV_BN;
            int gk = gk0 + r;
            int gc = tileCol0 + c;
            Vs[r][c] = (gk < T && gc < HS) ? blockV[(size_t)gk * HS + gc] : 0.0f;
        }
        __syncthreads();

        // each k: 4 P values x 4 V values so 16 multiply-adds
        for (int k = 0; k < PV_BK; ++k) {
            // register tiling
            float a[PV_TM], b[PV_TN];
            for (int i = 0; i < PV_TM; ++i) a[i] = Ps[ty + i * PV_TY][k];
            for (int j = 0; j < PV_TN; ++j) b[j] = Vs[k][tx + j * PV_TX];
            for (int i = 0; i < PV_TM; ++i) {
                for (int j = 0; j < PV_TN; ++j) acc[i][j] += a[i] * b[j];
            }
        }
        __syncthreads();
    }

    // write results to global
    for (int i = 0; i < PV_TM; ++i) {
        int gr = tileRow0 + ty + i * PV_TY;
        if (gr >= T) continue;
        for (int j = 0; j < PV_TN; ++j) {
            int gc = tileCol0 + tx + j * PV_TX;
            if (gc < HS) headOut[(size_t)gr * HS + gc] = acc[i][j];
        }
    }
}

void pv_forward(float* out, const float* P, const float* V, int B, int T, int NH, int HS) {
    dim3 block(PV_THREADS);
    dim3 grid(CEIL_DIV(HS, PV_BN), CEIL_DIV(T, PV_BM), B * NH);   // dims, tokens, heads
    pv_regtile_kernel<<<grid, block>>>(out, P, V, T, HS);
    cudaCheck(cudaGetLastError());
}

#endif // __PV_CUH__