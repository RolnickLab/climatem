#!/bin/bash
# Personal helper (stays in logs/, never committed). Usage: bash logs/queue_rollouts_after_heldgas.sh <jobs file> <npz prefix>
# Like queue_rollouts_after.sh, plus the four held-gas ssp370 rollouts (<npz prefix>_{asis,co2fix,ch4fix,bothfix}.npz).
cd "$HOME/projects/climatem/thesis"
n=${3:-0}
while read -r job m; do
  until ls -d $SCRATCH/results/$m/VALID_AUG_100* >/dev/null 2>&1; do
    st=$(sacct -X -n -j $job -o State | tr -d ' ')
    case "$st" in FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_MEMORY*|NODE_FAIL*) echo "$m: training $job is $st, no rollouts queued"; continue 2;; esac
    sleep 60
  done
  e=$m/$(basename $(ls -d $SCRATCH/results/$m/VALID_AUG_100* | head -1))
  for t in 4x ssp370 asis co2fix ch4fix bothfix; do
    extra=""; [ $t = ssp370 ] && extra="--rollout-scenarios ssp370"
    case $t in asis|co2fix|ch4fix|bothfix) extra="--rollout-scenarios ssp370 --custom-scenario-npz $2_$t.npz";; esac
    r=$(EXP_ID=$e ITER_ID=120000 START_DELAY=$((n*45)) sbatch --parsable -p long --cpus-per-task=4 --mem=24G -t 1:00:00 -J ro_${m#attention_B_}_$t -d afterok:$job logs/run_rollout_4xco2.sbatch $extra)
    echo "$r $m $t after $job"; n=$((n+1))
  done
done < "$1"
echo "all rollouts queued"
