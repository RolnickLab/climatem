#!/bin/bash
#SBATCH --job-name=fetch_4xco2
#SBATCH --partition=main-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=01:00:00
#SBATCH --output=logs/fetch_noresm_4xco2.%j.log
# Data download/processing belongs in a job, not on a login node (Mila guidelines). Output goes to $SCRATCH.
set -euo pipefail
cd "$HOME/projects/climatem/thesis"
source "$HOME/projects/climatem_mila_setup/activate_climatem.sh"
# the cvmfs Python has no system CA bundle: HTTPS from aiohttp/fsspec fails without this
export SSL_CERT_FILE="$(python -m certifi)"
python scripts/fetch_noresm_4xco2.py --out-root "$SCRATCH/cmip6_extra/CMIP6" --mirror gcs --variables ts tas
echo "exit $?"
