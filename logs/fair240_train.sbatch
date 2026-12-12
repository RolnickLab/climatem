#!/bin/bash
#SBATCH --job-name=fair240
#SBATCH --output=logs/fair240.%x.%j.out
#SBATCH --error=logs/fair240.%x.%j.out
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --ntasks-per-node=1
#SBATCH --nodes=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --partition=long
#SBATCH --exclude=cn-c004
# Personal run script (paths are mine) - stays in logs/, never committed.
# One training + tests of the 240-month global step on Julien's FaIR data (scripts/fair240_train.py).
# Usage: NAME=in240_level ARGS="--inputs 240 --target level" sbatch --job-name=$NAME logs/fair240_train.sbatch
set -euo pipefail
: "${NAME:?set NAME}"
cd "$HOME/projects/climatem/thesis"
module purge
module --quiet load python/3.10
module load cuda/12.4.1
source "$HOME/projects/climatem_mila_setup/activate_climatem.sh"
python -u scripts/fair240_train.py --subset "$SCRATCH/data/fair_julien_240/subset.npz" \
    --tests "$SCRATCH/data/fair_julien_240/tests.npz" --out "$SCRATCH/results/fair240/$NAME" ${ARGS:-}
