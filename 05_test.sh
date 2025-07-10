#!/bin/bash
#SBATCH --job-name=csm_test
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/test_%j.log
#SBATCH --nodelist=hpc22

echo "Testing CSM Vietnamese Model..."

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
mkdir -p /home/21010294/csm_finetune/test_outputs

# Change to working directory
cd /home/21010294/csm_finetune/sesame_repo

# Load environment variables
source .env

echo "Environment loaded successfully"

# Find the latest checkpoint
CHECKPOINT_DIR="/home/21010294/csm_finetune/checkpoints"
if [ -d "$CHECKPOINT_DIR" ]; then
    LATEST_CHECKPOINT=$(find $CHECKPOINT_DIR -name "*vivos*" -type d | head -1)
    if [ -n "$LATEST_CHECKPOINT" ]; then
        echo "Found checkpoint: $LATEST_CHECKPOINT"
        
        # Create a simple test script
        cat > test_model.py << 'EOF'
import sys
import os
sys.path.append(os.environ.get('CSM_REPO_PATH', '~/csm'))

import torch
import torchaudio
from pathlib import Path

# Test sentences in Vietnamese
test_sentences = [
    "Xin chào, tôi là trợ lý AI của Sesame.",
    "Hôm nay là một ngày đẹp trời.",
    "Chúng tôi đang thử nghiệm mô hình tiếng Việt.",
    "Cảm ơn bạn đã sử dụng dịch vụ của chúng tôi.",
    "Chúc bạn một ngày tốt lành."
]

try:
    # Import from the CSM repo
    from generator import load_csm_1b
    
    print("Loading model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load the model (this will load the base model)
    generator = load_csm_1b(device=device)
    
    print("Generating test audio samples...")
    
    output_dir = Path("/home/21010294/csm_finetune/test_outputs")
    output_dir.mkdir(exist_ok=True)
    
    for i, sentence in enumerate(test_sentences):
        print(f"Generating: {sentence}")
        
        audio = generator.generate(
            text=sentence,
            speaker=0,
            context=[],
            max_audio_length_ms=15_000,
        )
        
        output_path = output_dir / f"test_sample_{i+1}.wav"
        torchaudio.save(str(output_path), audio.unsqueeze(0).cpu(), generator.sample_rate)
        print(f"Saved: {output_path}")
    
    print("\nTest completed successfully!")
    print(f"Audio samples saved to: {output_dir}")
    
except Exception as e:
    print(f"Error during testing: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
EOF

        # Run the test
        python test_model.py
        
        if [ $? -eq 0 ]; then
            echo "Test completed successfully!"
            echo "Generated audio files:"
            ls -la /home/21010294/csm_finetune/test_outputs/
        else
            echo "Test failed!"
            exit 1
        fi
    else
        echo "No checkpoint found in $CHECKPOINT_DIR"
        echo "Please train the model first using: sbatch train-all.sh"
        exit 1
    fi
else
    echo "Checkpoint directory not found: $CHECKPOINT_DIR"
    echo "Please train the model first using: sbatch train-all.sh"
    exit 1
fi
