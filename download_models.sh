#!/bin/bash

# CSM Model Download Script - Run on login node (gw) with internet access
# This script downloads all required models for offline training

set -e  # Exit on any error

echo "CSM Model Download Script"
echo "========================"

# Load required modules and activate environment
module load cuda/11.8
source ~/miniconda3/etc/profile.d/conda.sh
conda activate csm_finetune

# Set up model cache directory
MODELS_DIR="/home/21010294/csm_finetune/models"
mkdir -p "$MODELS_DIR"

export HF_HOME="$MODELS_DIR"
export TRANSFORMERS_CACHE="$MODELS_DIR"

# Load HF token from .env file
cd /home/21010294/csm_finetune/sesame_repo
source .env
export HF_TOKEN=$HF_TOKEN

echo "Model cache directory: $MODELS_DIR"
echo "Using HF token: ${HF_TOKEN:0:10}..."
echo ""

# Check if HF token is available
if [ -z "$HF_TOKEN" ]; then
    echo "❌ HF_TOKEN not found in .env file!"
    echo "Please make sure the setup script completed successfully."
    exit 1
fi

# Download models using Python to ensure they're cached properly
echo "Downloading required models..."

python << 'EOF'
import os
import torch
from transformers import AutoTokenizer
from huggingface_hub import snapshot_download
import sys

models_dir = "/home/21010294/csm_finetune/models"
hf_token = os.environ.get('HF_TOKEN')

print(f"Using cache directory: {models_dir}")
print(f"Using HF token: {hf_token[:10] if hf_token else 'None'}...")

# Set environment variables
os.environ['HF_HOME'] = models_dir
os.environ['TRANSFORMERS_CACHE'] = models_dir

if not hf_token:
    print("❌ HF_TOKEN not found in environment!")
    sys.exit(1)

try:
    print("\n1. Downloading Llama-3.2-1B tokenizer...")
    print("   (Required for preprocessing, but not the full model)")
    
    # Download only the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        "meta-llama/Llama-3.2-1B",
        cache_dir=models_dir,
        token=hf_token
    )
    print("   ✓ Llama tokenizer downloaded successfully")
    
    # Clear memory
    del tokenizer
    
except Exception as e:
    print(f"   ❌ Failed to download Llama tokenizer: {e}")
    print("   This may cause preprocessing issues")

try:
    print("\n2. Downloading CSM-1B (contains embedded Llama backbone)...")
    
    # Download CSM model using snapshot_download to get all files
    snapshot_download(
        repo_id="sesame/csm-1b",
        cache_dir=models_dir,
        token=hf_token
    )
    print("   ✓ CSM-1B downloaded successfully")
    
except Exception as e:
    print(f"   ❌ Failed to download CSM-1B: {e}")
    sys.exit(1)

try:
    print("\n3. Downloading Mimi codec...")
    
    # The preprocessing specifically needs this file from moshiko
    from moshi.models import loaders
    print(f"   → Downloading {loaders.MIMI_NAME} from {loaders.DEFAULT_REPO}")
    
    from huggingface_hub import hf_hub_download
    
    # Download the specific Mimi tokenizer file that preprocessing needs
    mimi_path = hf_hub_download(
        repo_id=loaders.DEFAULT_REPO,  # kyutai/moshiko-pytorch-bf16
        filename=loaders.MIMI_NAME,     # tokenizer-e351c8d8-checkpoint125.safetensors
        cache_dir=models_dir,
        token=hf_token
    )
    print(f"   ✓ Mimi tokenizer downloaded to: {mimi_path}")
    
except Exception as e:
    print(f"   ❌ Failed to download Mimi tokenizer: {e}")
    print("   This will cause preprocessing to fail")
    sys.exit(1)

print("\n✓ All models downloaded successfully!")
print(f"Models cached in: {models_dir}")

EOF

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✓ Model download completed successfully!"
    echo "=========================================="
    echo ""
    echo "Downloaded models:"
    find "$MODELS_DIR" -name "*.bin" -o -name "*.safetensors" -o -name "config.json" | head -10
    echo ""
    echo "Cache directory size: $(du -sh $MODELS_DIR | cut -f1)"
    echo ""
    echo "Models are now available for offline training!"
    echo "You can proceed with: sbatch train-all.sh"
else
    echo ""
    echo "❌ Model download failed!"
    echo "Please check your HuggingFace access and try again."
    exit 1
fi
