# GPT-2 Inference in CUDA (ECE 408 / CS 483, Fall 2026)

A from-scratch CUDA implementation of the GPT-2 (124M) forward pass, built as the final project for ECE 408 / CS 483 (Applied Parallel Programming) at the University of Illinois Urbana-Champaign. Over three milestones we went from straightforward baseline kernels to an optimized implementation with Flash Attention, KV caching, Split-K and shape-aware matmul paths, all profiled with Nsight Systems and Nsight Compute on NVIDIA A40 GPUs (NCSA Delta).

This was a team project by **The Matrix**:

- Haoran Zhang (Nolan)
- Pratham Saxena
- Riley Gu
- Vijay Prashant Tallam

The full write-up, with profiling data for every optimization, is in [The_Matrix_Final_Report.pdf](The_Matrix_Final_Report.pdf).

## Results

Generation benchmark on an A40, Milestone 1 baseline vs. the final implementation (`kernels_final`):

| Workload | M1 baseline | kernels_final | Speedup |
| --- | --- | --- | --- |
| Prefill, 256-token prompt (tok/s) | 1,677 | 33,671 | 20.1x |
| Prefill, 768-token prompt (tok/s) | 1,707 | 36,526 | 21.4x |
| Decode, 256-token prompt (new tok/s) | 5.3 (uncached) | 565.9 | 107x |
| Decode, 768-token prompt (new tok/s) | 2.0 (uncached) | 409.3 | 205x |

## Who did what

Milestone 3 ownership, as listed in our final report:

| Optimization | Folder | Owner |
| --- | --- | --- |
| req_4: Flash Attention | `kernels_req_4` | Haoran Zhang |
| req_5: Local/Windowed Attention | `kernels_req_5` | Pratham Saxena |
| req_6: KV Caching | `kernels_req_6` | Vijay Prashant Tallam |
| op_7: Configuration Sweep | `kernels_op_7` | Riley Gu |
| op_9: `__restrict__` | `kernels_op_9` | Riley Gu |
| op_10: Split-K | `kernels_op_10` | Haoran Zhang |
| op_12: Shared Memory Padding | `kernels_op_12` | Pratham Saxena |
| op_13: Host Allocation Data Alignment | `kernels_op_13` | Riley Gu |
| op_19: Vectorized Memory Access | `kernels_op_19` | Riley Gu |
| Final implementation | `kernels_final` | Whole team |

### My contributions (Pratham Saxena)

- **Milestone 1 baseline:** the `gelu_forward` and `encoder_forward` kernels.
- **Milestone 2 matmul:** the matmul kernel across the required optimizations: joint shared-memory and register tiling with 64x64 block tiles and 4x4 register tiles (`kernels_req_0/matmul.cuh`), a TF32 Tensor Core version using WMMA (`kernels_req_1/matmul.cuh`) and a cuBLAS version (`kernels_req_2/matmul.cuh`), plus profiling of each.
- **req_5, local/windowed attention:** one fused kernel where each warp handles a query token, keeps the 129-key score window in shared memory and uses warp-shuffle reductions for the softmax, so nothing of size T x T is ever written to global memory. I completed the GPU half of `local_attn_verify.cu`; all eight golden-output tests pass.
- **op_12, shared memory padding:** traced a 16-way store bank conflict in my req_0 loader to the transposed shared-memory layout, fixed it with a 2-float row pad, and wrote `kernels_op_12/pad_sweep.sh` to sweep padding sizes with Nsight Compute. Store conflicts went from 6.64M to zero, and the four main matmuls got 11.4% faster.
- **Final matmul (`kernels_final/matmul.cuh`):** combined my req_0 kernel with my teammates' `__restrict__`, float4 loads, Split-K and tile-size work, and added a shape-aware dispatcher with four paths: a warp-per-column matrix-vector kernel for decode, last-token-only logits during cached prefill, and a 128x128 big-tile kernel with Split-K for prefill. Together these raised prefill throughput by 47% to 55%.

## Repository layout

| Path | What it is |
| --- | --- |
| `kernels/` | Milestone 1 baseline GPU kernels |
| `kernels_req_0` to `kernels_req_3` | Milestone 2 required optimizations (tiled matmul, Tensor Cores, cuBLAS, reductions) |
| `kernels_req_4` to `kernels_req_6` | Milestone 3 required optimizations |
| `kernels_op_*` | Milestone 3 optional optimizations, one folder each |
| `kernels_final/` | Final combined implementation |
| `gpt2.cuh` | Model definition and forward pass |
| `profiles/final/` | Final Nsight profiling job and results |
| `cpu_kernels/`, `utils/`, test and benchmark `.cu` files, `.slurm` jobs, `Makefile` | Course-provided reference code and harness |

## Building and running

The code targets NCSA Delta with Slurm. Build a target with `make`, then submit the matching job:

```
make test_gpt2
sbatch verify.slurm
```

Other jobs: `generation_bench.slurm` (throughput benchmark), `verify_kv_cache.slurm` (KV cache correctness), `local_attn_verify.slurm` (windowed attention tests) and `generate_tokens.slurm` (text completion). Model weights (`*.bin`) are not included.

## Acknowledgments

The project framework, CPU reference kernels, test harness and benchmarks were provided by the ECE 408 course staff and keep their original copyright notices. The project is based on Andrej Karpathy's [llm.c](https://github.com/karpathy/llm.c) (MIT License, see `LICENSE`). Our use of AI tools is disclosed in section 7 of the final report.

Course policy does not allow sharing ECE 408 project code outside the team, so this repository is kept private.
