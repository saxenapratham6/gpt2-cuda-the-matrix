# Compiler and flags
NVCC = nvcc
CFLAGS = -O3 -arch=sm_86 -std=c++17 -rdc=true -g -lineinfo $(EXTRA_CFLAGS)

# Include and library paths for cuBLAS
CUBLAS_INCLUDES = -I/usr/local/cuda/include
CUBLAS_LIBS = -L/usr/local/cuda/lib64 -lcublas -lcublasLt

# CUTLASS include path (header-only). Override with: make CUTLASS_DIR=/path/to/cutlass
CUTLASS_DIR ?= /work/hdd/bche/hshah6/cutlass
CUTLASS_INCLUDES = -I$(CUTLASS_DIR)/include

# Kernel files
KERNELS = $(wildcard kernels/*.cuh)
CPU_KERNELS = $(wildcard cpu_kernels/*.cuh)

# Default target
all: output_verification_rand test_gpt2 test_gpt2_kernels next_token_generation

# Individual targets
output_verification_rand: output_verification_rand.cu $(KERNELS) $(CPU_KERNELS)
	$(NVCC) $(CFLAGS) $(CUBLAS_INCLUDES) $(CUTLASS_INCLUDES) -c output_verification_rand.cu -o output_verification_rand.o
	$(NVCC) $(CFLAGS) -o output_verification_rand output_verification_rand.o $(CUBLAS_LIBS)

test_gpt2: test_gpt2.cu $(KERNELS)
	$(NVCC) $(CFLAGS) $(CUBLAS_INCLUDES) $(CUTLASS_INCLUDES) -c test_gpt2.cu -o test_gpt2.o
	$(NVCC) $(CFLAGS) -o test_gpt2 test_gpt2.o $(CUBLAS_LIBS)

test_gpt2_kernels: test_gpt2_kernels.cu $(KERNELS)
	$(NVCC) $(CFLAGS) $(CUBLAS_INCLUDES) $(CUTLASS_INCLUDES) -c test_gpt2_kernels.cu -o test_gpt2_kernels.o
	$(NVCC) $(CFLAGS) -o test_gpt2_kernels test_gpt2_kernels.o $(CUBLAS_LIBS)

next_token_generation: next_token_generation.cu $(KERNELS)
	$(NVCC) $(CFLAGS) $(CUBLAS_INCLUDES) $(CUTLASS_INCLUDES) -c next_token_generation.cu -o next_token_generation.o
	$(NVCC) $(CFLAGS) -o next_token_generation next_token_generation.o $(CUBLAS_LIBS)

# Milestone 3 verification targets (build explicitly: make local_attn_verify / make verify_kv_cache)
local_attn_verify: local_attn_verify.cu $(KERNELS) $(CPU_KERNELS)
	$(NVCC) $(CFLAGS) $(CUBLAS_INCLUDES) $(CUTLASS_INCLUDES) -c local_attn_verify.cu -o local_attn_verify.o
	$(NVCC) $(CFLAGS) -o local_attn_verify local_attn_verify.o $(CUBLAS_LIBS)

verify_kv_cache: verify_kv_cache.cu $(KERNELS)
	$(NVCC) $(CFLAGS) $(CUBLAS_INCLUDES) $(CUTLASS_INCLUDES) -c verify_kv_cache.cu -o verify_kv_cache.o
	$(NVCC) $(CFLAGS) -o verify_kv_cache verify_kv_cache.o $(CUBLAS_LIBS)

# Milestone 3 generation benchmark, which times the final implementation (make generation_bench)
generation_bench: generation_bench.cu gpt2.cuh $(KERNELS)
	$(NVCC) $(CFLAGS) $(CUBLAS_INCLUDES) $(CUTLASS_INCLUDES) -c generation_bench.cu -o generation_bench.o
	$(NVCC) $(CFLAGS) -o generation_bench generation_bench.o $(CUBLAS_LIBS)

# Competition self-check (Milestone 3 release): the same prompts and geometric-mean tokens/sec as the leaderboard
competition_metrics: competition.cu $(KERNELS)
	$(NVCC) $(CFLAGS) $(CUBLAS_INCLUDES) $(CUTLASS_INCLUDES) -c competition.cu -o competition.o
	$(NVCC) $(CFLAGS) -o competition_metrics competition.o $(CUBLAS_LIBS)

# Clean target
clean:
	rm -f *.o output_verification_rand test_gpt2 test_gpt2_kernels next_token_generation local_attn_verify verify_kv_cache generation_bench $(DEV_BINARIES)

.PHONY: all clean output_verification_rand test_gpt2 test_gpt2_kernels next_token_generation local_attn_verify verify_kv_cache competition_metrics generation_bench
