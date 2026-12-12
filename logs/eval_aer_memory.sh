#!/bin/bash
# Personal helper (paths are mine), never committed. Evaluates the 36 rollouts of the six models trained with the
# ocean response to aerosols (attention_B_ebm_{ghg,sf}_aer_seed{1,3,4}) into the experiment folders.
# Run from the worktree root after `source ~/projects/climatem_mila_setup/activate_climatem.sh`.
set -uo pipefail
STATS=$(ls $SCRATCH/data/healpix_data_reducedim_4/*scenarios_historical*train+val_statistics.npy)
SF=docs/experiments/2026-12-04_single_forcing_runs/rollouts_aerosol_memory
AO=docs/experiments/2026-12-05_effect_tests/rollouts_aerosol_only
CA=docs/experiments/2026-12-05_effect_tests/rollouts_cleaner_air
mkdir -p "$SF"
run() {  # run <scenario> <out dir> <suffix of the gmst name>
    local args=()
    for t in ghg sf; do
        for s in 1 3 4; do
            args+=("${t}aer_s${s}_$3=$(ls -d $SCRATCH/results/attention_B_ebm_${t}_aer_seed$s/VALID_AUG*)")
        done
    done
    # the script also draws an overview png with a fixed name: write to a side folder so older pngs stay as they are
    local tmp="$2/aermem_$1"
    python scripts/evaluate_4xco2_rollout.py --scenario "$1" --stats "$STATS" --out "$tmp" "${args[@]}" 2>&1 | grep -v Warning | tail -12
    cp "$tmp"/gmst_*.npz "$2"/
    cp "$tmp/summary.csv" "$2/summary_aermem_$1.csv"
}
run abrupt-4xCO2 "$SF" 4x
run ssp370 "$SF" 370
run custom-frozen2015 "$SF" 370frozen
run custom-aeronly "$AO" aer
run custom-ctrl1850 "$AO" ctrl
run custom-lowntcf "$CA" swap
