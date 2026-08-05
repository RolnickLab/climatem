#!/usr/bin/bash

#SBATCH --job-name=run_single                                           # Set name of job
#SBATCH --output=run_single_output.txt                                  # Set location of output file
#SBATCH --error=run_single_error.txt                                    # Set location of error file
#SBATCH --gpus-per-task=1                                               # Ask for 1 GPU
#SBATCH --cpus-per-task=8                                               # Ask for 4 CPUs
#SBATCH --ntasks-per-node=1                                             # Ask for 4 CPUs
#SBATCH --nodes=1                                                       # Ask for 4 CPUs
#SBATCH --mem=128G                                                       # Ask for 32 GB of RAM
#SBATCH --time=12:00:00                                                 # The job will run for 2 hours
#SBATCH --partition=long                                                # Ask for long partition

# 0. Clear the environment
module purge


# 3. Enable expandable allocator to avoid fragmentation
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 3. Get a unique port for this job based on the job ID
export MASTER_PORT=$(expr 10000 + $(echo -n $SLURM_JOBID | tail -c 4))
export MASTER_ADDR="127.0.0.1"


export TORCH_DISTRIBUTED_DEBUG=INFO
export TORCH_CPP_LOG_LEVEL=INFO

# Optional first argument: path to a config JSON. Defaults to the usual SAVAR config, so
# `./run_single_jsonfile.sh` behaves exactly as before.
#
# main_picabu.py resolves its --config-path as `Path.cwd().parent / "configs" / <arg>`.
# An ABSOLUTE path works (pathlib drops the left operand), but a relative one like
# `configs/foo.json` gets doubled into `.../configs/configs/foo.json`. So resolve to an
# absolute path here and fail early with a clear message instead of inside torchrun.
#
# Any remaining arguments are forwarded verbatim to main_picabu.py, so per-run overrides
# work alongside (or without) a config path:
#   ./run_single_jsonfile.sh                                    # default config
#   ./run_single_jsonfile.sh other.json                         # different config
#   ./run_single_jsonfile.sh --hp optim_params.crps_coeff=0     # default config + override
REPO="$HOME/projects/climatem"
CONFIG="$REPO/configs/single_param_file_savar.json"
# Treat the first argument as the config only when it is not itself a flag; otherwise it
# belongs to main_picabu.py and must not be swallowed here.
if [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; then
    CONFIG="$1"
    shift
    if [ ! -f "$CONFIG" ]; then
        for cand in "$REPO/$CONFIG" "$REPO/configs/$(basename "$CONFIG")"; do
            if [ -f "$cand" ]; then CONFIG="$cand"; break; fi
        done
    fi
fi
if [ ! -f "$CONFIG" ]; then
    echo "ERROR: config not found: $CONFIG" >&2
    exit 1
fi
CONFIG="$(readlink -f "$CONFIG")"

echo "=== calling accelerate with config: $CONFIG ${*:+| overrides: $*}"

# Make sure to change program file path to correct dir
accelerate launch \
    --machine_rank=$SLURM_NODEID \
    --num_cpu_threads_per_process=8 \
    --main_process_ip=$MASTER_ADDR \
    --main_process_port=$MASTER_PORT \
    --num_processes=1 \
    --num_machines=1 \
    --gpu_ids='all' \
    $HOME/projects/climatem/scripts/main_picabu.py --config-path "$CONFIG" "$@"
