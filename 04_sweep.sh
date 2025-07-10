#!/bin/bash
#SBATCH --job-name=csm_sweep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=logs/sweep_%j.log
#SBATCH --nodelist=hpc22

echo "Starting CSM Hyperparameter Sweep for Vietnamese..."

# Load modules and activate environment
module load cuda/11.8
source ~/miniconda3/etc/profile.d/conda.sh
conda activate csm_finetune

# Set environment variables
export NO_TORCH_COMPILE=1
export CUDA_VISIBLE_DEVICES=0

# Set model cache paths for offline access
export HF_HOME=/home/21010294/csm_finetune/models
export TRANSFORMERS_CACHE=/home/21010294/csm_finetune/models
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Create directories
mkdir -p /home/21010294/csm_finetune/logs
mkdir -p /home/21010294/csm_finetune/sweep_results

# Change to working directory
cd /home/21010294/csm_finetune/sesame_repo

# Load environment variables
source .env

echo "Environment loaded successfully"
echo "Starting hyperparameter sweep..."

# Check if preprocessed data exists
if [ ! -f "/home/21010294/csm_finetune/processed_data/tokens.hdf5" ]; then
    echo "Error: Tokenized data not found! Please run preprocessing first:"
    echo "sbatch 02_preprocess.sh"
    exit 1
fi

# Run hyperparameter sweep
python sweep.py \
    --data /home/21010294/csm_finetune/processed_data/tokens.hdf5 \
    --sweep_config ./configs/sweep.yaml \
    --output_dir /home/21010294/csm_finetune/sweep_results \
    --n_epochs 5 \
    --n_trials 20 \
    --n_gpus 1

echo "Hyperparameter sweep completed!"
echo "Results saved to: /home/21010294/csm_finetune/sweep_results"
