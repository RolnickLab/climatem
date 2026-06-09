#!/usr/bin/bash

#SBATCH --job-name=savar_ssp245
#SBATCH --output=savar_ssp245_output.txt
#SBATCH --error=savar_ssp245_error.txt
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --ntasks-per-node=1
#SBATCH --nodes=1
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --partition=normal

module purge

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export MASTER_PORT=$(expr 10000 + $(echo -n $SLURM_JOBID | tail -c 4))
export MASTER_ADDR="127.0.0.1"

export TORCH_DISTRIBUTED_DEBUG=INFO
export TORCH_CPP_LOG_LEVEL=INFO

echo "=== calling accelerate (ssp245)"

accelerate launch \
    --machine_rank=$SLURM_NODEID \
    --num_cpu_threads_per_process=8 \
    --main_process_ip=$MASTER_ADDR \
    --main_process_port=$MASTER_PORT \
    --num_processes=1 \
    --num_machines=1 \
    --gpu_ids='all' \
    $HOME/projects/climatem/scripts/main_picabu.py --config-path $HOME/projects/climatem/configs/single_param_file_savar_ssp245.json
