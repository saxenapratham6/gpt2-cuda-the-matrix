#!/bin/bash
#SBATCH --job-name="generation_bench"
#SBATCH --output="generation_bench_output.out"
#SBATCH --error="generation_bench_errors.err"
#SBATCH --partition=gpuA40x4
#SBATCH --mem=12G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --constraint="projects"
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=closest
#SBATCH --account=bche-delta-gpu
#SBATCH -t 00:25:00

module reset

echo -e "job $SLURM_JOBID is starting on `hostname`\n\n"

# Milestone 3 generation benchmark: the KV-cached prefill and decode speeds
# that the final implementation is graded on (M3_README.md). Build it with
# `make generation_bench` from the kernels you want to time. gpu_watch.sh
# records the GPU's clocks while it runs, and warns if they show that the GPU
# ran slower than a normal A40; then run the job again on another node.
./gpu_watch.sh srun ./generation_bench

# Add --uncached to compare with uncached generation, for your report:
# ./gpu_watch.sh srun ./generation_bench --uncached
