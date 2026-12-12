#!/bin/bash
#SBATCH --job-name=fetch_sf
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=logs/fetch_noresm_single_forcing.%j.log
# Data download belongs in a job, not on a login node (Mila guidelines). Output goes to $SCRATCH.
set -euo pipefail
cd "$HOME/projects/climatem/thesis"
source "$HOME/projects/climatem_mila_setup/activate_climatem.sh"
export SSL_CERT_FILE="$(python -m certifi)"
python -u scripts/fetch_noresm_single_forcing.py --out-root "$SCRATCH/cmip6_extra/CMIP6" --workers 4 --runs \
  hist-GHG:r1i1p1f1 ssp245-GHG:r1i1p1f1 ssp370-lowNTCF:r1i1p1f1 \
  hist-GHG:r2i1p1f1 hist-GHG:r3i1p1f1 ssp370-lowNTCF:r2i1p1f1 ssp370-lowNTCF:r3i1p1f1
echo "exit $?"
