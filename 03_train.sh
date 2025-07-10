#!/bin/bash
#SBATCH --job-name=csm_finetune
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/train_%j.log
#SBATCH --nodelist=hpc22

echo "Starting CSM Finetuning for Vietnamese..."

# Load modules and activate environment
module load cuda/11.8
source ~/miniconda3/etc/profile.d/conda.sh
conda activate csm_finetune

# Set environment variables
export NO_TORCH_COMPILE=1
export CUDA_VISIBLE_DEVICES=0

# Source environment variables from .env file
if [ -f .env ]; then
    set -o allexport
    source .env
    set +o allexport
    echo "✓ Environment variables loaded from .env"
else
    echo "⚠ .env file not found, using defaults"
    export AUDIO_NUM_CODEBOOKS=32
    export OFFLINE_MODE=true
fi

# Set model cache paths for offline access
export HF_HOME=/home/21010294/csm_finetune/models
export TRANSFORMERS_CACHE=/home/21010294/csm_finetune/models
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Set W&B to offline mode
export WANDB_MODE=offline
export WANDB_SILENT=true

# Create logs and checkpoints directories
mkdir -p /home/21010294/csm_finetune/logs
mkdir -p /home/21010294/csm_finetune/checkpoints

# Change to working directory
cd /home/21010294/csm_finetune/sesame_repo

# Load environment variables
source .env

echo "Environment loaded successfully"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "GPU: $(python -c 'import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"No GPU\")')"
echo "GPU memory: $(python -c 'import torch; print(f\"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB\" if torch.cuda.is_available() else \"No GPU\")')"

# Check if preprocessed data exists
if [ ! -f "/home/21010294/csm_finetune/processed_data/tokens.hdf5" ]; then
    echo "Error: Tokenized data not found! Please run preprocessing first:"
    echo "sbatch 02_preprocess.sh"
    exit 1
fi

echo "Starting finetuning..."

# Run finetuning with Vietnamese sample sentences
python train.py \
    --data /home/21010294/csm_finetune/processed_data/tokens.hdf5 \
    --config ./configs/finetune_param_defaults.yaml \
    --output_dir /home/21010294/csm_finetune/checkpoints \
    --wandb_project "csm-vietnamese-finetune" \
    --wandb_name "vivos-dataset-finetune-$(date +%Y%m%d-%H%M)" \
    --n_epochs 25 \
    --log_every 10 \
    --val_every 100 \
    --save_every 500 \
    --gen_every 500 \
    --gen_sentences "Xin chào từ Sesame AI. Chúng tôi đang huấn luyện mô hình tiếng Việt." \
    2>&1 | tee logs/training_$(date +%Y%m%d-%H%M).log

echo "Training completed!"

# Check if final checkpoint exists
if [ -d "/home/21010294/csm_finetune/checkpoints" ] && [ "$(ls -A /home/21010294/csm_finetune/checkpoints)" ]; then
    echo "Success: Checkpoints saved in /home/21010294/csm_finetune/checkpoints"
    echo "Available checkpoints:"
    ls -la /home/21010294/csm_finetune/checkpoints/
else
    echo "Warning: No checkpoints found"
fi

echo "Training logs saved to: logs/training_$(date +%Y%m%d-%H%M).log"
