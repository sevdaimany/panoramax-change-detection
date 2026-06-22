#!/bin/bash
#SBATCH --job-name=cyws360
#SBATCH --partition=jean-zellou
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=3
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=12
#SBATCH --mem=256G
#SBATCH --time=0
#SBATCH -e ./logs/err-%j.err
#SBATCH -o ./logs/log-%j.out

export HF_HOME=/mnt/common/hdd/home/SImany/huggingface
export TORCH_HOME=/mnt/common/hdd/home/SImany/TORCH_HOME
export TRANSFORMERS_CACHE=$HF_HOME
export HUGGINGFACE_HUB_CACHE=$HF_HOME

echo "HF_HOME is set to: $HF_HOME"

eval "$(conda shell.bash hook)"


conda activate my360

# Increase file descriptor limit
ulimit -n 65535

srun python -u train.py