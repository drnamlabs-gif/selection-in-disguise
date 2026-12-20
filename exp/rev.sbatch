#!/bin/bash
#SBATCH --job-name=gpemrev
#SBATCH --partition=general
#SBATCH --constraint=ib3
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=24:00:00
#SBATCH --array=0-499
#SBATCH --output=logs/r_%a.out
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd ~/gpem_rev
~/miniconda3/envs/gponl/bin/python run_rev.py $SLURM_ARRAY_TASK_ID 500 > /dev/null
