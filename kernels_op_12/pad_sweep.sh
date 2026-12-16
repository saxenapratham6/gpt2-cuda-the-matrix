#!/bin/bash
# op_12: sweep shared-memory padding for the matmul and record bank conflicts, time and occupancy.
# Run from the repo root on a GPU node with ncu access (perf,nvperf constraint), e.g.
#   srun ... bash kernels_op_12/pad_sweep.sh > kernels_op_12/pad_sweep_results.txt
NCU=/usr/local/cuda/bin/ncu
METRICS=gpu__time_duration.sum,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,\
smsp__sass_inst_executed_op_shared_st.sum,\
smsp__sass_inst_executed_op_shared_ld.sum,\
sm__warps_active.avg.pct_of_peak_sustained_active

cp kernels/matmul.cuh /tmp/matmul_baseline_backup.cuh

for PAD in 0 1 2 3 4 8 16 32 64; do
  sed "s/#define SMEM_PAD .*/#define SMEM_PAD $PAD/" kernels_op_12/matmul.cuh > kernels/matmul.cuh
  make test_gpt2_kernels > /dev/null 2>&1 || { echo "PAD=$PAD build failed"; continue; }
  echo "===== PAD=$PAD  (smem per block = $((2 * 16 * (64 + PAD) * 4)) bytes) ====="
  $NCU -k regex:matmul --launch-count 5 --metrics $METRICS ./test_gpt2_kernels 2>&1 \
    | grep -E "matmul_forward_kernel|duration|bank_conflicts|inst_executed|warps_active"
done

cp /tmp/matmul_baseline_backup.cuh kernels/matmul.cuh
echo "restored kernels/matmul.cuh"
