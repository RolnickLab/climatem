#!/bin/bash
#SBATCH --job-name=ro4x
#SBATCH --output=logs/rollout4x.%j.out
#SBATCH --error=logs/rollout4x.%j.err
#SBATCH --gpus-per-task=l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --ntasks-per-node=1
#SBATCH --nodes=1
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --partition=long
# Personal run script (paths are mine) — stays in logs/, never committed.
# a3 test: Shan's particle-filter rollout (rollout_bf.py: 1027 months of abrupt-4xCO2, 20x50 particles) on a trained
# model, with the 4xCO2 block taken from NorESM2-LM in $SCRATCH/cmip6_extra (held-out; never trained on).
# Usage: EXP_ID=attention_B/VALID_AUG_..._094822 sbatch logs/run_rollout_4xco2.sbatch
#   EXP_ID = path of the run folder relative to $SCRATCH/results (its params.json is the config).
set -euo pipefail
: "${EXP_ID:?set EXP_ID=<results subfolder>/<run folder>}"
# rollouts that start in the same second can fail reading the statistics file; START_DELAY (seconds) spreads them out
sleep "${START_DELAY:-0}"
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
echo "EXP_ID=$EXP_ID  iter=${ITER_ID:-200000}  x4 source: NorESM2-LM @ $SCRATCH/cmip6_extra/CMIP6"
cd scripts
accelerate launch \
    --num_cpu_threads_per_process=8 \
    --main_process_ip="$MASTER_ADDR" \
    --main_process_port="$MASTER_PORT" \
    --num_processes=1 \
    --num_machines=1 \
    --gpu_ids='all' \
    "${ROLLOUT_SCRIPT:-rollout_bf.py}" --config-path params.json --exp-id "$EXP_ID" --iter-id "${ITER_ID:-200000}" \
        --hp data_params.x4_model=NorESM2-LM \
        --hp "data_params.x4_data_dir=$SCRATCH/cmip6_extra/CMIP6" "$@"
echo "exit $?"
