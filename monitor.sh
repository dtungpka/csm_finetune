#!/bin/bash

# CSM Training Monitor Script
# Usage: ./monitor.sh [job_id]

echo "CSM Training Monitor"
echo "==================="

if [ $# -eq 1 ]; then
    JOB_ID=$1
    echo "Monitoring specific job: $JOB_ID"
else
    echo "Monitoring latest CSM jobs..."
fi

echo ""

# Show SLURM job status
echo "Current SLURM Jobs:"
echo "-------------------"
if [ $# -eq 1 ]; then
    squeue -j $JOB_ID --format="%.10i %.12j %.8T %.10u %.12M %.12l %.6D %R"
else
    squeue -u $(whoami) --format="%.10i %.12j %.8T %.10u %.12M %.12l %.6D %R" | grep -E "(csm|JOBID)"
fi

echo ""

# Show recent log files
echo "Recent Log Files:"
echo "----------------"
LOG_DIR="/home/21010294/csm_finetune/logs"
if [ -d "$LOG_DIR" ]; then
    ls -la $LOG_DIR/*.log 2>/dev/null | tail -10
else
    echo "Log directory not found: $LOG_DIR"
fi

echo ""

# Show latest training progress if available
echo "Latest Training Progress:"
echo "------------------------"
LATEST_LOG=$(ls -t $LOG_DIR/train*_*.log 2>/dev/null | head -1)
if [ -n "$LATEST_LOG" ]; then
    echo "From: $LATEST_LOG"
    echo ""
    # Show last 20 lines with key training metrics
    tail -n 20 "$LATEST_LOG" | grep -E "(Epoch|Loss|Validation|Error|Completed|GPU|CUDA)"
else
    echo "No training logs found"
fi

echo ""

# Show GPU usage if job is running
echo "GPU Status:"
echo "----------"
RUNNING_JOBS=$(squeue -u $(whoami) -t RUNNING --format="%.10i" --noheader | grep -v JOBID)
if [ -n "$RUNNING_JOBS" ]; then
    echo "GPU utilization for running jobs:"
    for job in $RUNNING_JOBS; do
        echo "Job $job:"
        # Try to get GPU info from the job (this might not work on all clusters)
        srun --jobid=$job --pty nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv 2>/dev/null || echo "  GPU info not available"
    done
else
    echo "No running jobs found"
fi

echo ""

# Show checkpoint status
echo "Checkpoint Status:"
echo "-----------------"
CHECKPOINT_DIR="/home/21010294/csm_finetune/checkpoints"
if [ -d "$CHECKPOINT_DIR" ]; then
    find $CHECKPOINT_DIR -name "*.pt" -o -name "*.pth" -o -name "checkpoint*" 2>/dev/null | head -5
    echo "Total checkpoints: $(find $CHECKPOINT_DIR -name "*.pt" -o -name "*.pth" -o -name "checkpoint*" 2>/dev/null | wc -l)"
else
    echo "Checkpoint directory not found: $CHECKPOINT_DIR"
fi

echo ""

# Show disk usage
echo "Disk Usage:"
echo "----------"
echo "Project directory: $(du -sh /home/21010294/csm_finetune 2>/dev/null | cut -f1)"
if [ -d "$CHECKPOINT_DIR" ]; then
    echo "Checkpoints: $(du -sh $CHECKPOINT_DIR 2>/dev/null | cut -f1)"
fi
if [ -d "$LOG_DIR" ]; then
    echo "Logs: $(du -sh $LOG_DIR 2>/dev/null | cut -f1)"
fi

echo ""
echo "Monitor completed at: $(date)"
