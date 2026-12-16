#ifndef __PV_CUH__
#define __PV_CUH__

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>
#include "../utils/cuda_utils.cuh"

// req_2: P @ V using cuBLAS, one strided-batched GEMM over all B*NH heads
//   P:   [B, NH, T, T]   row-major per head
//   V:   [B, NH, T, HS]  row-major per head
//   out: [B, NH, T, HS]  row-major per head
// cublasSgemm standard format: C = (alpha * A) * B + beta * C
// V needs to come first as V^T changes dimensions which need to fix the matching
void pv_forward(float* out, const float* P, const float* V, int B, int T, int NH, int HS) {
    const float alpha = 1.0f;
    const float beta  = 0.0f;

    cublasCheck(cublasSgemmStridedBatched(
        cublas_handle,                            
        CUBLAS_OP_N, CUBLAS_OP_N,
        HS, T, T,                                         // bc of internal cublas transpose of P and V, V^T becomes 64 x T and P^T stays T x T
        &alpha,
        V,   HS, (long long)T * HS,                       // A = V^T, lda, stride to next head
        P,   T,  (long long)T * T,                        // B = P^T, ldb, stride to next head
        &beta,
        out, HS, (long long)T * HS,                       // C = out^T, ldc, stride to next head
        B * NH));                                         // one GEMM per head, number of batches * heads per batch
}

#endif // __PV_CUH__