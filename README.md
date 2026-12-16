# GPT-2 Inference in CUDA

A from-scratch CUDA implementation of the GPT-2 (124M) forward pass. It starts from simple GPU kernels for every layer of the model (embeddings, layer norm, matmul, attention, GELU, residual) and builds up to an optimized inference engine with Flash Attention, KV caching, Split-K and shape-aware matmul paths. Everything was profiled with Nsight Systems and Nsight Compute on NVIDIA A40 GPUs.

I built this as part of a four-person team project at the University of Illinois Urbana-Champaign. The sections below describe the whole system and then the parts I built myself.

## Results

Generation throughput on an A40, first working version vs. the final optimized version (`kernels_final`):

| Workload | Baseline | Optimized | Speedup |
| --- | --- | --- | --- |
| Prefill, 256-token prompt (tok/s) | 1,677 | 33,671 | 20.1x |
| Prefill, 768-token prompt (tok/s) | 1,707 | 36,526 | 21.4x |
| Decode, 256-token prompt (new tok/s) | 5.3 (no cache) | 565.9 | 107x |
| Decode, 768-token prompt (new tok/s) | 2.0 (no cache) | 409.3 | 205x |

## How it works

GPT-2 is a decoder-only transformer: each of its 12 layers runs layer norm, multi-head causal self-attention, a residual add, another layer norm, a feed-forward block (matmul, GELU, matmul) and a second residual add. Inference has two phases with very different costs:

- **Prefill** processes the whole prompt at once. Every matmul has hundreds of rows, so it is compute bound.
- **Decode** generates one token at a time. Every matmul has a single row, so it is limited by how fast the weights can be read from memory.

The optimized version handles both. Attention uses a Flash Attention kernel that never materializes the full T x T score matrix, decode reuses keys and values through a KV cache, and the matmul picks a different kernel depending on the shape of the problem. Other optimizations in the final build include `__restrict__` pointers, float4 vectorized loads, tuned tile sizes, Split-K for small grids and aligned host allocations.

## My work

- **Baseline kernels:** the GELU and token/position embedding (encoder) kernels.
- **Matrix multiplication:** a tiled matmul using shared memory with 64x64 block tiles and 4x4 register tiles per thread, a TF32 Tensor Core version using WMMA, and a cuBLAS version, with profiling of each (`kernels_req_0`, `kernels_req_1`, `kernels_req_2`).
- **Windowed attention (`kernels_req_5`):** a single fused kernel where each warp handles one query token, keeps its 129-key score window in shared memory and computes the softmax with warp-shuffle reductions, so nothing of size T x T ever touches global memory. Run time grows roughly linearly with sequence length. I wrote the GPU side of `local_attn_verify.cu`, and all eight golden-output tests pass.
- **Shared memory padding (`kernels_op_12`):** traced a 16-way shared-memory bank conflict in the matmul loader to its transposed tile layout and fixed it with a 2-float row pad. I wrote `pad_sweep.sh` to sweep padding sizes under Nsight Compute; the measured conflicts matched the bank formula at every size. Store conflicts dropped from 6.64M to zero and the four main matmuls got 11.4% faster.
- **Final matmul (`kernels_final/matmul.cuh`):** merged the tiled matmul with the vectorized-load, Split-K and tile-size work into one `matmul_forward` that picks between four paths by problem shape:
  - a warp-per-column matrix-vector kernel for decode, reaching 565 new tokens/s on 256-token prompts;
  - last-token-only logits during cached prefill, which skips about 30% of the work on a 768-token prompt;
  - a 128x128 big-tile kernel (8x8 outputs per thread, float4 shared-memory traffic) for prefill, measured at 11 to 17 TFLOPS;
  - Split-K on the big-tile kernel so small grids still fill all 84 SMs.

  Together these raised prefill throughput by 47% to 55%.

## Repository layout

| Path | What it is |
| --- | --- |
| `kernels/` | First working GPU kernels |
| `kernels_req_*`, `kernels_op_*` | One folder per optimization, each built and profiled on its own |
| `kernels_final/` | Final combined implementation |
| `gpt2.cuh` | Model definition and forward pass |
| `profiles/final/` | Final Nsight profiling job and results |
| `cpu_kernels/`, `utils/`, test and benchmark `.cu` files, `.slurm` jobs, `Makefile` | Reference CPU code, test harness and benchmarks |
| `The_Matrix_Final_Report.pdf` | Full write-up with profiling data |

## Building and running

The code targets a Slurm GPU cluster (NCSA Delta). Build a target with `make`, then submit the matching job:

```
make test_gpt2
sbatch verify.slurm
```

Other jobs: `generation_bench.slurm` (throughput), `verify_kv_cache.slurm` (KV cache correctness), `local_attn_verify.slurm` (windowed attention tests) and `generate_tokens.slurm` (text completion). Model weights (`*.bin`) are not included.

## Acknowledgments

Built for ECE 408 / CS 483 (Applied Parallel Programming) at UIUC, Fall 2026. The CPU reference kernels, test harness and benchmarks came from the course staff and keep their original copyright notices. The project is based on Andrej Karpathy's [llm.c](https://github.com/karpathy/llm.c) (MIT License, see `LICENSE`).
