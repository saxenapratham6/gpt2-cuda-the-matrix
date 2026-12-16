#ifndef __QK_CUH__
#define __QK_CUH__

#include <cuda_runtime.h>
#include "../utils/cuda_utils.cuh"


// Launcher called from attention_forward
void qk_forward(float* preatt, const float* q, const float* k, int B, int T, int NH, int HS) {
    const float alpha = 1.0f;
    const float beta = 0.0f;

    cublasCheck(cublasSgemmStridedBatched(
        cublas_handle, CUBLAS_OP_T, CUBLAS_OP_N, 
        T, T, HS, 
        &alpha, k, HS, T*HS, 
        q, HS, T*HS, 
        &beta, preatt, T, T*T, 
        B*NH
    ));

}

#endif // __QK_CUH__