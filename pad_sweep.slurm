#!/bin/bash
#SBATCH --job-name="pad_sweep"
#SBATCH --output="kernels_op_12/pad_sweep_results.txt"
#SBATCH --error="pad_sweep.err"
#SBATCH --partition=gpuA40x4
#SBATCH --mem=12G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --constraint="projects,perf,nvperf"
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=closest
#SBATCH --account=bche-delta-gpu
#SBATCH -t 00:45:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=psaxena5@illinois.edu

module reset
bash kernels_op_12/pad_sweep.sh
