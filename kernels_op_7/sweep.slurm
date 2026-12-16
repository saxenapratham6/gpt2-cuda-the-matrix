#!/bin/bash
#SBATCH --job-name="op7_sweep"
#SBATCH --output="op7_sweep.out"
#SBATCH --error="op7_sweep.err"
#SBATCH --partition=gpuA40x4
#SBATCH --mem=12G
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --constraint="projects"
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=closest
#SBATCH --account=bche-delta-gpu
#SBATCH -t 00:45:00

module reset

echo -e "job $SLURM_JOBID is starting on `hostname`\n\n"

for TM in 16 32 64; do
    for TK in 8 16 32; do
        make -B generation_bench EXTRA_CFLAGS="-DTILE_M=$TM -DTILE_K=$TK"
        echo "TILE_M=$TM TILE_K=$TK"
        ./gpu_watch.sh srun ./generation_bench
    done
done