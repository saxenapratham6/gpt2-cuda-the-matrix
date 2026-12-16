#ifndef __MATMUL_KERNEL_CUH__
#define __MATMUL_KERNEL_CUH__

#include <cstdio>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "../utils/cuda_utils.cuh"
#include "cublas_handle.cuh"

#define MATMUL_BIAS_BLOCK 256

__global__ void matmul_add_bias_kernel(float* out, const float* bias, int BT, int OC) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < BT * OC)
    {
        out[idx] += bias[idx % OC];
    }
}

void matmul_forward(float* out, const float* inp, const float* weight, const float* bias,
                    int B, int T, int C, int OC) {
    int BT = B * T;

    float alpha = 1.0f;
    float beta = 0.0f;

    cublasHandle_t handle = get_cublas_handle();

    cublasStatus_t status = cublasSgemm(handle,
                                        CUBLAS_OP_T, CUBLAS_OP_N,
                                        OC, BT, C,
                                        &alpha,
                                        weight, C,
                                        inp, C,
                                        &beta,
                                        out, OC);

    if (status != CUBLAS_STATUS_SUCCESS)
    {
        printf("cublasSgemm failed with status %d\n", (int)status);
    }

    if (bias != NULL)
    {
        int total = BT * OC;
        matmul_add_bias_kernel<<<CEIL_DIV(total, MATMUL_BIAS_BLOCK), MATMUL_BIAS_BLOCK>>>(out, bias, BT, OC);
        cudaGetLastError();
    }
}


#endif // __MATMUL_KERNEL_CUH__
