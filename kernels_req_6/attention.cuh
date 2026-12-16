#ifndef __ATTENTION_KV_CACHE_TEMPLATE_CUH__
#define __ATTENTION_KV_CACHE_TEMPLATE_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"
#include "softmax.cuh"

extern bool g_enable_kv_cache; // Toggles KV-caching logic
extern float* g_kv_cache;      // Pointer to the GPU-allocated KV cache buffer
extern int g_layer_idx;        // Tracks the current transformer layer, useful for knowing when to switch to decode
extern bool g_is_prefill;      // True during the initial prompt, False during token generation
extern int g_current_pos;      // Tracks the absolute sequence position during Decode, helps index into the KV cache

constexpr int KV_CACHE_MAX_LAYERS = 12;
constexpr int KV_CACHE_MAX_SEQ_LEN = 1024;

// --- Suggested Kernel Placeholders (TODO: Add your regular attention kernel here, and any other kernels you may need) ---
__global__ void permute_kernel(float* q, float* k, float* v, const float* inp, int B, int N, int NH, int d) {
    // Implement this

    // input dim: [B, T, 3, NH, d]
    // output dim: 3 * [B, NH, T, d]
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // flat output idx
    int total = B * N * NH * d;

    if (idx >= total) return;

    // Convert the flat [B, NH, N, d] output index to its coordinates.
    int j = idx % d;
    int t = (idx / d) % N;
    int h = (idx / (N * d)) % NH;
    int b = idx / (NH * N * d);

    // Find this token's [Q, K, V] input region and the matching head/channel.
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

    // Convert the flat [B, N, NH, d] output index to its coordinates.
    int j = idx % d;
    int h = (idx / d) % NH;
    int t = (idx / (NH * d)) % N;
    int b = idx / (NH * N * d);

    // Read the same element from the input's [B, NH, N, d] layout.
    out[idx] = inp[b * NH * N * d + h * N * d + t * d + j];
}


__global__ void qk_product_kernel(float* preatt, const float* q, const float* k, int B, int T, int NH, int HS) {
    // Q @ K^T
    // q, k, v: [B, NH, T, HS]
    // output: [B, NH, T, T]

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * NH * T * T) return;

    // Treat each query token as a row and each key token as a column.
    int row = idx / T;
    int col = idx % T;
    int matrix_idx = row / T;

    // Dot this query with the key at col within the same batch and head.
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

    // Each output element combines one attention row with one value channel.
    int row = idx / HS;
    int col = idx % HS;
    int matrix_idx = row / T;

    float sum = 0.0f;
    for (int i = 0; i < T; ++i) {
        sum += P[row * T + i] * V[(matrix_idx * T + i) * HS + col];
    }
    out[idx] = sum;
}

/**
 * Kernel to store the newly computed Key and Value into the global KV cache. 
 * CAN BE FUSED WITH QKV MATMUL
 * In Prefill: Stores T tokens for the current layer.
 * In Decode: Stores 1 token at g_current_pos for the current layer.
 */
__global__ void store_kv_kernel(float *kv_cache, const float *qkvr, int B, int T, int C, int NH, int g_layer_idx, int g_prefill_pos) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * C) return;
    
    int j = idx % C;
    int t = (idx/C) % T;
    int b = idx / (T * C);

    int HS = C / NH;
    int h = j / HS;
    int d = j % HS;
    int pos = g_prefill_pos + t;

    // QKV projections are stored as three [B, NH, T, HS] regions.
    size_t src = ((size_t)b * NH + h) * T * HS + (size_t)t * HS + d;
    // Cache layout is [layer, batch, sequence position, channel], with K and V in separate halves.
    size_t cache_idx = (((size_t)g_layer_idx * B + b) * KV_CACHE_MAX_SEQ_LEN + pos) * C + j;
    size_t cache_half = (size_t)12 * B * KV_CACHE_MAX_SEQ_LEN * C;
    size_t qkv_elements = (size_t)B * T * C;

    kv_cache[cache_idx] = qkvr[qkv_elements + src];
    kv_cache[cache_half + cache_idx] = qkvr[2 * qkv_elements + src];
   
}

/**
 * Kernel to compute the attention for the Decode phase (T=1).
 * This involves:
 * 1. Extracting the current Query (Q)
 * 2. Gathering all previous Keys (K) and Values (V) from the cache
 * 3. Computing attention using the new Q and cached KV values.
 */
__global__ void decode_attention_kernel(float *out, const float * qkvr, const float *kv_cache, int B, int C, int NH, int g_layer_idx, int g_decode_pos) {
    // Implement T=1 attention logic using the KV cache
    // One block handles one batch item and one attention head.
    int b = blockIdx.y;
    int h = blockIdx.x;
    if(b >= B || h >= NH) return;

    int HS = C / NH;
    int context_len = g_decode_pos + 1;

    const float *q = qkvr + (size_t)b * C + h * HS;
    
    size_t cache_base = ((size_t)g_layer_idx * B + b) * KV_CACHE_MAX_SEQ_LEN * C;
    size_t cache_half = (size_t)KV_CACHE_MAX_LAYERS * B * KV_CACHE_MAX_SEQ_LEN * C;

    const float* k_cache = kv_cache + cache_base;
    const float* v_cache = kv_cache + cache_half + cache_base;
    float* out_head = out + (size_t)b * C + h * HS;

    int tid = threadIdx.x;

    __shared__ float scores[KV_CACHE_MAX_SEQ_LEN];

    // Compute one or more query-key scores per thread.
    // Each score is the dot product of the current query and a cached key.
    for (int t = tid; t < context_len; t += blockDim.x) {
        float score = 0.0f;
        const float* k = k_cache + (size_t)t * C + h * HS;

        for (int d = 0; d < HS; ++d) {
            score += q[d] * k[d];
        }

        scores[t] = score;
    }
    __syncthreads();

    // Normalize scores across the available context before using them as value weights.
    if (tid == 0) {
        // Match the baseline's sequential softmax reduction to limit decode drift.
        float max_score = -FLT_MAX;
        for (int t = 0; t < context_len; ++t) {
            max_score = fmaxf(max_score, scores[t]);
        }

        const float scale = 1.0 / sqrtf(HS);
        float denominator = 0.0f;
        for (int t = 0; t < context_len; ++t) {
            scores[t] = expf(scale * (scores[t] - max_score));
            denominator += scores[t];
        }

        const float inv_denominator = 1.0f / denominator;
        for (int t = 0; t < context_len; ++t) {
            scores[t] *= inv_denominator;
        }
    }
    __syncthreads();

    // Each thread computes one output channel as a weighted sum of cached values.
    if (tid < HS) {
        float value = 0.0f;
        for (int t = 0; t < context_len; ++t) {
            const float* v = v_cache + (size_t)t * C + h * HS;
            value += scores[t] * v[tid];
        }
        out_head[tid] = value;
    }

}

void attention_forward(float* out, float* qkvr, float* att, float* inp, int B, int T, int C, int NH) {
    // 1. Check if KV-caching is enabled, used by the verification script
    if (!g_enable_kv_cache) {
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
        return;
    }

    static int kv_cache_batch_size = 0;
    static int kv_cache_channels = 0;


    // 2. Initialize KV Cache if necessary
    if (g_kv_cache == nullptr || kv_cache_batch_size != B || kv_cache_channels != C) {
        // TODO: Allocate the KV cache, based accordingly to the model parameters
        // Option 1: Allocate a very big kv cache to store all the tokens
        if(g_kv_cache != nullptr){
            cudaCheck(cudaFree(g_kv_cache));
        }

        // Allocate separate regions for K and V each shaped [L][B][T][C]
        size_t kv_elements = 2 * KV_CACHE_MAX_LAYERS * (size_t)B * KV_CACHE_MAX_SEQ_LEN * C;
        cudaCheck(cudaMalloc((void **)&g_kv_cache, kv_elements * sizeof(float)));
        cudaCheck(cudaMemset(g_kv_cache, 0, kv_elements * sizeof(float)));

        kv_cache_batch_size = B;
        kv_cache_channels = C;
    }

    if (g_is_prefill) {
        // --- PREFILL PHASE ---
        // During prefill, we process the entire input sequence (T > 1).
        
        // A. Store the K and V results from this layer into the cache.
        //    The projections are available in 'inp' (the QKV matmul output).
        
        // B. Run standard baseline attention for the initial prompt tokens.

        // C. Update the global layer index to track progress through the model.
        int HS = C / NH;
        int elements = B * T * C;
        float *q, *k, *v;
        q = qkvr;
        k = qkvr + elements;
        v = qkvr + 2 * elements;
        int threads = 256;

        permute_kernel<<<CEIL_DIV(elements, threads), threads>>>(q, k, v, inp, B, T, NH, HS);

        store_kv_kernel<<<CEIL_DIV(elements,threads), threads>>>(g_kv_cache, qkvr, B, T, C, NH, g_layer_idx, 0);

        // Q @ K^T
        qk_product_kernel<<<CEIL_DIV(B * NH * T * T, threads), threads>>>(inp, q, k, B, T, NH, HS);

        // Softmax
        float scale = 1.0 / sqrtf(HS);
        softmax_forward_kernel<<<CEIL_DIV(B * NH * T, threads), threads>>>(att, scale, inp, B * NH, T);

        // P @ V
        attn_matmul_kernel<<<CEIL_DIV(elements, threads), threads>>>(inp, att, v, B, T, NH, HS);

        // unpermute from [B, NH, T, HS] to [B, T, NH, HS]
        unpermute_kernel<<<CEIL_DIV(elements, threads), threads>>>(inp, out, B, T, NH, HS);


        g_layer_idx++;
        if (g_layer_idx == 12) {
            g_layer_idx = 0;
            g_is_prefill = false; // Transition to Decode phase for the next token
        }
    } else {
        // --- DECODE PHASE ---
        // During decode, we only process the single newest token (T = 1).
        
        // A. Store the single new Key and Value for this step into the cache at g_current_pos.
        
        // B. Run specialized Decode Attention.
        //    This requires reading the history of Keys and Values from the cache
        //    to compute the output for the current token.
        //    TODO: Don't forget to scale your attention scores
        //    TODO: Ensure the output shapes match the next layer
        
        // C. Update the global state.
        int HS = C / NH;
        int elements = B * T * C;
        int threads = 256;
        float *q, *k, *v;
        q = qkvr;
        k = qkvr + elements;
        v = qkvr + 2 * elements;

        permute_kernel<<<CEIL_DIV(elements, threads), threads>>>(q, k, v, inp, B, T, NH, HS);
        
        store_kv_kernel<<<CEIL_DIV(elements,threads), threads>>>(g_kv_cache, qkvr, B, T, C, NH, g_layer_idx, g_current_pos);

        dim3 decode_grid(NH, B);
        decode_attention_kernel<<<decode_grid, threads>>>(out, qkvr, g_kv_cache, B, C, NH, g_layer_idx, g_current_pos);

        g_layer_idx++;
        if (g_layer_idx == 12) {
            g_layer_idx = 0;
            g_current_pos++; // Advance the sequence position
        }
    }
}

#endif // __ATTENTION_KV_CACHE_TEMPLATE_CUH__
