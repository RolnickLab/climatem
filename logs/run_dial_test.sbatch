#!/bin/bash
#SBATCH --job-name=dial
#SBATCH --output=logs/dial.%j.out
#SBATCH --error=logs/dial.%j.err
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=4
#SBATCH --ntasks-per-node=1
#SBATCH --nodes=1
#SBATCH --mem=24G
#SBATCH --time=1:00:00
#SBATCH --partition=long
# Personal run script (paths are mine) — stays in logs/, never committed.
# Dial test (scripts/dial_test.py): no training, reads one trained formula model.
# Usage: CONFIG=<config file name> RUN_NAME=<results folder> SEED=<seed> sbatch logs/run_dial_test.sbatch
set -euo pipefail
cd "$HOME/projects/climatem/thesis"
module purge
module --quiet load python/3.10
module load cuda/12.4.1
source "$HOME/projects/climatem_mila_setup/activate_climatem.sh"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SSL_CERT_FILE="$(python -m certifi)"
export PYTHONPATH="$HOME/projects/climatem/thesis${PYTHONPATH:+:$PYTHONPATH}"
export MASTER_PORT=$(expr 10000 + $(echo -n "$SLURM_JOBID" | tail -c 4))
export MASTER_ADDR="127.0.0.1"

export DIAL_RUN="$(ls -d "$SCRATCH/results/$RUN_NAME"/*/ | head -1)"
export DIAL_OUT="$HOME/projects/climatem/thesis/docs/experiments/2026-12-10_why_60_months/dial_test_${RUN_NAME}.csv"
echo "DIAL_RUN=$DIAL_RUN"
mkdir -p "$SCRATCH/results/dial_test_tmp"

cd scripts
accelerate launch \
    --num_cpu_threads_per_process=4 \
    --main_process_ip="$MASTER_ADDR" \
    --main_process_port="$MASTER_PORT" \
    --num_processes=1 \
    --num_machines=1 \
    --gpu_ids='all' \
    dial_test.py --config-path "$CONFIG" \
    --hp exp_params.random_seed="$SEED" --hp 'exp_params.exp_path=$SCRATCH/results/dial_test_tmp/'
echo "exit $?"
