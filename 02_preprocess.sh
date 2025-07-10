#!/bin/bash
#SBATCH --job-name=csm_preprocess
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/preprocess_%j.log
#SBATCH --nodelist=hpc22

echo "Starting CSM Data Preprocessing..."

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

# Create logs directory
mkdir -p /home/21010294/csm_finetune/logs

# Change to working directory
cd /home/21010294/csm_finetune/sesame_repo

# Load environment variables
source .env

echo "Environment loaded successfully"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "GPU count: $(python -c 'import torch; print(torch.cuda.device_count())')"

# Run pretokenization
echo "Starting pretokenization..."
python pretokenize.py \
    --train_data /home/21010294/csm_finetune/processed_data/train_metadata.json \
    --val_data /home/21010294/csm_finetune/processed_data/val_metadata.json \
    --output /home/21010294/csm_finetune/processed_data/tokens.hdf5 \
    --device cuda \
    --save_every 50

echo "Pretokenization completed!"
echo "Tokenized data saved to: /home/21010294/csm_finetune/processed_data/tokens.hdf5"

# Check the output file
if [ -f "/home/21010294/csm_finetune/processed_data/tokens.hdf5" ]; then
    echo "Success: Tokenized data file created"
    echo "File size: $(du -h /home/21010294/csm_finetune/processed_data/tokens.hdf5)"
else
    echo "Error: Tokenized data file not found!"
    exit 1
fi
