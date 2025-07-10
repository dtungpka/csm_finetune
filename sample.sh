#!/bin/bash
#SBATCH --job-name=yolov10_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=05:00:00
#SBATCH --output=output_%j.log
#SBATCH --nodelist=hpc23

module load cuda/11.8

source ~/miniconda3/etc/profile.d/conda.sh
conda activate yolov10

python -c "import torch; print('CUDA available:', torch.cuda.is_available())"

python train_yolov10.py
