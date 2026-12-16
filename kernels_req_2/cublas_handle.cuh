#ifndef __CUBLAS_HANDLE_CUH__
#define __CUBLAS_HANDLE_CUH__

#include <cublas_v2.h>

// One shared handle, created on first use
inline cublasHandle_t get_cublas_handle() {
    static cublasHandle_t handle = nullptr;
    if (handle == nullptr) {
        cublasCreate(&handle);
    }
    return handle;
}

#endif