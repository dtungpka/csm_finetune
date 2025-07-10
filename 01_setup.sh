#!/bin/bash

# CSM Finetune Setup Script - Run on login node (gw) with internet access
# This script sets up the complete environment for CSM finetuning

set -e  # Exit on any error

echo "Starting CSM Finetune Setup..."

# Load required modules
module load cuda/11.8

# Setup conda environment
echo "Setting up conda environment..."
source ~/miniconda3/etc/profile.d/conda.sh

# Create new environment for CSM finetuning
ENV_NAME="csm_finetune"
if conda env list | grep -q "^${ENV_NAME} "; then
    echo "Environment ${ENV_NAME} already exists. Removing it..."
    conda env remove -n ${ENV_NAME} -y
fi

echo "Creating new conda environment: ${ENV_NAME}"
conda create -n ${ENV_NAME} python=3.10 -y
conda activate ${ENV_NAME}

# Clone the original CSM repository if it doesn't exist
CSM_REPO_PATH="$HOME/csm"
if [ ! -d "$CSM_REPO_PATH" ]; then
    echo "Cloning CSM repository..."
    cd $HOME
    git clone https://github.com/SesameAILabs/csm.git
    cd csm
    git checkout 836f886515f0dec02c22ed2316cc78904bdc0f36
    cd -
else
    echo "CSM repository already exists at $CSM_REPO_PATH"
fi

# Install PyTorch with CUDA support first
echo "Installing PyTorch with CUDA 11.8 support..."
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia -y

# Install other requirements from sesame_repo
echo "Installing requirements..."
cd /home/21010294/csm_finetune/sesame_repo

# Install remaining packages
pip install tokenizers==0.21.0
pip install transformers==4.49.0
pip install huggingface_hub==0.28.1
pip install moshi==0.2.2
pip install torchtune==0.4.0
pip install torchao==0.9.0
pip install wandb==0.19.6
pip install optuna
pip install pandas
pip install tqdm 
pip install h5py
pip install python-dotenv

# Install silentcipher
echo "Installing silentcipher..."
pip install git+https://github.com/SesameAILabs/silentcipher@master

# Install additional dependencies for audio processing
pip install librosa
pip install soundfile

# Create .env file
echo "Creating .env file..."
MODELS_DIR="/home/21010294/csm_finetune/models"
mkdir -p "$MODELS_DIR"

# Create HuggingFace token file for automatic authentication
HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
mkdir -p "$(dirname "$HF_TOKEN_PATH")"
echo "REMOVED" > "$HF_TOKEN_PATH"
echo "HuggingFace token configured for automatic authentication"

cat > .env << EOF
WANDB_API_KEY=REMOVED
CSM_REPO_PATH=$CSM_REPO_PATH
NO_TORCH_COMPILE=1
HF_HOME=$MODELS_DIR
TRANSFORMERS_CACHE=$MODELS_DIR
HF_TOKEN=REMOVED
AUDIO_NUM_CODEBOOKS=32
EOF

echo ""
echo "=========================================="
echo "IMPORTANT: Next steps to complete setup"
echo "=========================================="
echo ""
echo "1. ✓ WANDB_API_KEY configured in .env file"
echo "2. ✓ HuggingFace token configured automatically"
echo ""
echo "3. Download models for offline training:"
echo "   conda activate ${ENV_NAME}"
echo "   ./download_models.sh"
echo ""
echo "4. Then start training:"
echo "   sbatch train-all.sh"
echo ""
echo "Setup script completed!"
