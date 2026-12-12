#!/bin/bash
#SBATCH --job-name=attention
#SBATCH --output=logs/attention.%j.out
#SBATCH --error=logs/attention.%j.err
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=8
#SBATCH --ntasks-per-node=1
#SBATCH --nodes=1
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --partition=long
# `main` caps a user at 48 G / 2 GPUs (QOS main-partition); `long` has no QOS cap, 7-day max — Shan's script uses it too.
# Personal run script (paths are mine) — stays in logs/, never committed.
# Attention global transition (thesis): same as the baseline sbatch, config chosen via $CONFIG.
# Usage: CONFIG=single_param_file_condition_attention_B_mila.json sbatch logs/run_attention.sbatch [--hp ...]   (default: attention_A)
set -euo pipefail
cd "$HOME/projects/climatem/thesis"
module purge
module --quiet load python/3.10
module load cuda/12.4.1
source "$HOME/projects/climatem_mila_setup/activate_climatem.sh"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# cvmfs Python has no CA bundle: cartopy's Natural Earth download (first plot) fails without this
export SSL_CERT_FILE="$(python -m certifi)"
# the venv has climatem installed editable from ~/projects/climatem (multivar_v2); make THIS worktree's code win
export PYTHONPATH="$HOME/projects/climatem/thesis${PYTHONPATH:+:$PYTHONPATH}"
export MASTER_PORT=$(expr 10000 + $(echo -n "$SLURM_JOBID" | tail -c 4))
export MASTER_ADDR="127.0.0.1"
mkdir -p "$SCRATCH/data/healpix_data_reducedim_4" "$SCRATCH/results/attention_A" "$SCRATCH/results/attention_B"

# main_picabu.py resolves the config as <cwd>/../configs/<name>, so run from scripts/
cd scripts
accelerate launch \
    --num_cpu_threads_per_process=8 \
    --main_process_ip="$MASTER_ADDR" \
    --main_process_port="$MASTER_PORT" \
    --num_processes=1 \
    --num_machines=1 \
    --gpu_ids='all' \
    main_picabu.py --config-path "${CONFIG:-single_param_file_condition_attention_A_mila.json}" "$@"
echo "exit $?"
