#ifndef __LOCAL_ATTENTION_GPU_CUH__
#define __LOCAL_ATTENTION_GPU_CUH__

// req_5: Local / Windowed Attention (GPU)
//
// Each query token q_t only attends to keys in [max(0, q_t - WINDOW_SIZE), q_t].
// This matches cpu_kernels/local_attention.cuh exactly, which uses
// k_start = max(0, q_t - WINDOW_SIZE), so a full window holds WINDOW_SIZE + 1 keys.
//
// Note: the include guard is deliberately different from the CPU file's
// (LOCAL_ATTENTION_CUH), otherwise this file would be skipped when both are included.

#include <cuda_runtime.h>
#include <float.h>
#include <math.h>

#ifndef WINDOW_SIZE
#define WINDOW_SIZE 128
#endif

#define LA_SPAN    (WINDOW_SIZE + 1)   // max keys per query (q_t - WINDOW_SIZE .. q_t)
#define LA_WARPS   4                   // queries (warps) per block
#define LA_DIV(a, b) (((a) + (b) - 1) / (b))

// [B, T, 3, NH, HS] -> 3 x [B, NH, T, HS]
__global__ void local_permute_kernel(float* q, float* k, float* v, const float* inp,
                                     int B, int T, int NH, int HS) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * NH * HS;
    if (idx >= total) return;

    int hs = idx % HS;
    int t  = (idx / HS) % T;
    int nh = (idx / (T * HS)) % NH;
    int b  = idx / (NH * T * HS);

    int base = b * T * 3 * NH * HS + t * 3 * NH * HS + nh * HS + hs;
    q[idx] = inp[base + 0 * NH * HS];
    k[idx] = inp[base + 1 * NH * HS];
    v[idx] = inp[base + 2 * NH * HS];
}

// [B, NH, T, HS] -> [B, T, NH, HS]
__global__ void local_unpermute_kernel(const float* inp, float* out,
                                       int B, int T, int NH, int HS) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * NH * HS;
    if (idx >= total) return;

    int hs = idx % HS;
    int nh = (idx / HS) % NH;
    int t  = (idx / (NH * HS)) % T;
    int b  = idx / (NH * T * HS);

    out[idx] = inp[b * NH * T * HS + nh * T * HS + t * HS + hs];
}

// One warp handles one query row (b, nh, q_t) and does all three steps:
// scores in the window, softmax over the window, weighted sum of V.
// Nothing of size T x T is ever written to global memory.
__global__ void local_attention_kernel(float* y, const float* q, const float* k, const float* v,
                                       int BNH, int T, int HS, float scale) {
    extern __shared__ float smem[];

    int warp = threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    int row  = blockIdx.x * LA_WARPS + warp;      // flat index into [B*NH, T]

    float* q_s = smem + warp * (HS + LA_SPAN);    // this warp's query vector
    float* w_s = q_s + HS;                        // this warp's window scores/weights

    if (row >= BNH * T) return;                   // whole warp exits together (only __syncwarp below)

    int bh  = row / T;
    int q_t = row % T;

    const float* q_row  = q + (size_t)row * HS;
    const float* k_base = k + (size_t)bh * T * HS;
    const float* v_base = v + (size_t)bh * T * HS;

    for (int h = lane; h < HS; h += 32) q_s[h] = q_row[h];
    __syncwarp();

    int k_start = max(0, q_t - WINDOW_SIZE);
    int n = q_t - k_start + 1;                    // keys in this window (<= LA_SPAN)

    // 1) scaled scores for keys inside the window
    float maxval = -FLT_MAX;
    for (int j = lane; j < n; j += 32) {
        const float* k_row = k_base + (size_t)(k_start + j) * HS;
        float s = 0.0f;
        for (int h = 0; h < HS; h++) s += q_s[h] * k_row[h];
        s *= scale;
        w_s[j] = s;
        maxval = fmaxf(maxval, s);
    }
    for (int off = 16; off > 0; off >>= 1)
        maxval = fmaxf(maxval, __shfl_xor_sync(0xffffffff, maxval, off));

    // 2) softmax over the window only
    float sum = 0.0f;
    for (int j = lane; j < n; j += 32) {
        float e = expf(w_s[j] - maxval);
        w_s[j] = e;
        sum += e;
    }
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_xor_sync(0xffffffff, sum, off);
    float inv_sum = 1.0f / sum;
    __syncwarp();                                 // all weights visible to every lane

    // 3) weighted sum of V; lanes split the head dimension so V reads are coalesced
    for (int h = lane; h < HS; h += 32) {
        float acc = 0.0f;
        for (int j = 0; j < n; j++)
            acc += w_s[j] * v_base[(size_t)(k_start + j) * HS + h];
        y[(size_t)row * HS + h] = acc * inv_sum;
    }
}

// Same interface as local_attention_forward_cpu. All pointers are device pointers.
//   out:  [B, T, NH*HS]          final output
//   qkvr: [3, B, NH, T, HS]      scratch for permuted q, k, v
//   inp:  [B, T, 3, NH, HS]      input; reused as scratch after the permute (like the CPU code)
void local_attention_forward_gpu(float* out, float* qkvr, float* inp,
                                 int B, int T, int NH, int HS) {
    int N = B * T * NH * HS;
    float* q = qkvr + 0 * N;
    float* k = qkvr + 1 * N;
    float* v = qkvr + 2 * N;

    int threads = 256;
    local_permute_kernel<<<LA_DIV(N, threads), threads>>>(q, k, v, inp, B, T, NH, HS);

    float scale = 1.0f / sqrtf((float)HS);
    int rows = B * NH * T;
    size_t smem = LA_WARPS * (HS + LA_SPAN) * sizeof(float);
    local_attention_kernel<<<LA_DIV(rows, LA_WARPS), LA_WARPS * 32, smem>>>(inp, q, k, v, B * NH, T, HS, scale);

    local_unpermute_kernel<<<LA_DIV(N, threads), threads>>>(inp, out, B, T, NH, HS);
}

#endif // __LOCAL_ATTENTION_GPU_CUH__
