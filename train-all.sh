#!/bin/bash
#SBATCH --job-name=csm_train_all
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=logs/train_all_%j.log
#SBATCH --nodelist=hpc22

echo "=========================================="
echo "CSM Vietnamese Finetuning - Complete Pipeline"
echo "=========================================="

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
# Don't use strict offline mode, but prefer local files
export HF_HUB_DISABLE_PROGRESS_BARS=1

# Set W&B to offline mode for HPC without internet
export WANDB_MODE=offline
export WANDB_SILENT=true

# Create directories
mkdir -p /home/21010294/csm_finetune/logs
mkdir -p /home/21010294/csm_finetune/checkpoints

# Change to working directory
cd /home/21010294/csm_finetune/sesame_repo

# Load environment variables
source .env

echo "Environment Information:"
echo "- CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "- GPU: $(python -c 'import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "No GPU")')"
echo "- GPU memory: $(python -c 'import torch; print(f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB" if torch.cuda.is_available() else "No GPU")')"
echo "- Working directory: $(pwd)"
echo "- Models cache: $HF_HOME"
echo ""

# Check if models are downloaded
echo "Checking offline model availability..."
if [ ! -d "/home/21010294/csm_finetune/models" ] || [ -z "$(ls -A /home/21010294/csm_finetune/models 2>/dev/null)" ]; then
    echo "❌ Error: Models not found in offline cache!"
    echo "Please run on the login node (gw) first:"
    echo "  conda activate csm_finetune"
    echo "  huggingface-cli login"
    echo "  ./download_models.sh"
    exit 1
fi

echo "✓ Offline models available"
echo "Cache size: $(du -sh /home/21010294/csm_finetune/models | cut -f1)"
echo ""

# Step 1: Check if preprocessing is needed
echo "Step 1: Checking preprocessed data..."
if [ ! -f "/home/21010294/csm_finetune/processed_data/tokens.hdf5" ]; then
    echo "Tokenized data not found. Starting preprocessing..."
    
    python pretokenize.py \
        --train_data /home/21010294/csm_finetune/processed_data/train_metadata.json \
        --val_data /home/21010294/csm_finetune/processed_data/val_metadata.json \
        --output /home/21010294/csm_finetune/processed_data/tokens.hdf5 \
        --device cuda \
        --save_every 50
    
    if [ $? -eq 0 ]; then
        echo "✓ Preprocessing completed successfully"
    else
        echo "✗ Preprocessing failed!"
        exit 1
    fi
else
    echo "✓ Preprocessed data found"
fi

echo ""

# Step 2: Start finetuning
echo "Step 2: Starting finetuning..."
echo "Training configuration:"
echo "- Dataset: VIVOS Vietnamese speech"
echo "- Model: CSM-1B"
echo "- Language: Vietnamese"
echo "- Epochs: 25"
echo ""

# Create a timestamp for this run
TIMESTAMP=$(date +%Y%m%d-%H%M%S)
RUN_NAME="vivos-vietnamese-${TIMESTAMP}"

python train.py \
    --data /home/21010294/csm_finetune/processed_data/tokens.hdf5 \
    --config ./configs/finetune_param_defaults.yaml \
    --output_dir /home/21010294/csm_finetune/checkpoints/${RUN_NAME} \
    --wandb_project "csm-vietnamese-finetune" \
    --wandb_name "${RUN_NAME}" \
    --n_epochs 25 \
    --log_every 10 \
    --val_every 100 \
    --save_every 500 \
    --gen_every 500 \
    --gen_sentences "Xin chào từ Sesame AI. Chúng tôi đang huấn luyện mô hình tiếng Việt. Đây là một câu thử nghiệm để kiểm tra chất lượng âm thanh." \
    2>&1 | tee /home/21010294/csm_finetune/logs/training_${TIMESTAMP}.log

# Check training result
if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✓ Training completed successfully!"
    echo "=========================================="
    echo "Results summary:"
    echo "- Checkpoints: /home/21010294/csm_finetune/checkpoints/${RUN_NAME}"
    echo "- Training log: /home/21010294/csm_finetune/logs/training_${TIMESTAMP}.log"
    echo "- W&B project: csm-vietnamese-finetune"
    echo "- Run name: ${RUN_NAME}"
    
    # List generated checkpoints
    if [ -d "/home/21010294/csm_finetune/checkpoints/${RUN_NAME}" ]; then
        echo ""
        echo "Available checkpoints:"
        ls -la /home/21010294/csm_finetune/checkpoints/${RUN_NAME}/
    fi
    
    # Show final few lines of training log
    echo ""
    echo "Final training log excerpt:"
    tail -n 20 /home/21010294/csm_finetune/logs/training_${TIMESTAMP}.log
    
else
    echo ""
    echo "=========================================="
    echo "✗ Training failed!"
    echo "=========================================="
    echo "Check the logs for details:"
    echo "- /home/21010294/csm_finetune/logs/training_${TIMESTAMP}.log"
    echo "- $(readlink -f logs/train_all_${SLURM_JOB_ID}.log)"
    exit 1
fi

echo ""
echo "=========================================="
echo "Training pipeline completed!"
echo "Time: $(date)"
echo "=========================================="
