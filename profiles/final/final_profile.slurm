#!/bin/bash
#SBATCH --job-name="final_prof"
#SBATCH --output="final_profile.out"
#SBATCH --error="final_profile.err"
#SBATCH --partition=gpuA40x4
#SBATCH --mem=24G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --constraint="projects,perf,nvperf"
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=closest
#SBATCH --account=bche-delta-gpu
#SBATCH -t 00:30:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=psaxena5@illinois.edu

module reset
for P in 256 768; do
  echo "=========== nsys, prompt $P ==========="
  nsys profile -o $HOME/final_nsys_$P --force-overwrite true --stats=true \
    ./generation_bench --prompt-lengths $P --generation-lengths 2 --repeats 1 2>&1 | grep -A 16 "cuda_gpu_kern_sum"
done
echo "=========== ncu, matmul kernels, prompt 768 ==========="
/usr/local/cuda/bin/ncu -k regex:"matmul_big|matmul_gemv|matmul_tiled" --launch-count 12 --set full \
  -o $HOME/final_matmul_ncu --force-overwrite ./generation_bench --prompt-lengths 768 --generation-lengths 2 --repeats 1
/usr/local/cuda/bin/ncu --import $HOME/final_matmul_ncu.ncu-rep --page details --print-units base \
  | grep -E "matmul_|Duration|Compute \(SM\) Throughput|Memory Throughput|Achieved Occupancy|DRAM Throughput"
