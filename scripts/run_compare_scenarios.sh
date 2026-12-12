#!/usr/bin/bash

#SBATCH --job-name=compare_scenarios
#SBATCH --output=compare_scenarios_output.txt
#SBATCH --error=compare_scenarios_error.txt
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=4
#SBATCH --ntasks-per-node=1
#SBATCH --nodes=1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --partition=normal

module purge

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== running scenario comparison"

python $HOME/projects/climatem/scripts/compare_scenarios.py \
    --scenarios piControl historical ssp119 ssp126 ssp245 ssp370 ssp585 \
    --time-len 10000 \
    --amplitude-scale 3.5 \
    --out $HOME/projects/climatem/compare_scenarios_all.png
