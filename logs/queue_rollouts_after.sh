#!/bin/bash
# Personal helper (stays in logs/, never committed). Usage: bash logs/queue_rollouts_after.sh <jobs file>
# Jobs file lines: "<training job id> <results folder name>". For each: wait until the run folder exists, then queue
# the abrupt-4xCO2 and the ssp370 rollout behind the training.
cd "$HOME/projects/climatem/thesis"
n=0
while read -r job m; do
  until ls -d $SCRATCH/results/$m/VALID_AUG_100* >/dev/null 2>&1; do
    st=$(sacct -X -n -j $job -o State | tr -d ' ')
    rs=$(squeue -h -j $job -o %r 2>/dev/null)
    case "$st$rs" in FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_MEMORY*|NODE_FAIL*|*DependencyNeverSatisfied*) echo "$m: training $job is $st $rs, no rollouts queued"; continue 2;; esac
    sleep 60
  done
  e=$m/$(basename $(ls -d $SCRATCH/results/$m/VALID_AUG_100* | head -1))
  for t in 4x ssp370; do
    extra=""; [ $t = ssp370 ] && extra="--rollout-scenarios ssp370"
    r=$(EXP_ID=$e ITER_ID=120000 START_DELAY=$((n*45)) sbatch --parsable -p long --cpus-per-task=4 --mem=24G -t 1:00:00 -J ro_${m#attention_B_}_$t -d afterok:$job logs/run_rollout_4xco2.sbatch $extra)
    echo "$r $m $t after $job"; n=$((n+1))
  done
done < "$1"
echo "all rollouts queued"
