#!/bin/bash
# Personal helper (stays in logs/, never committed).
# Usage: nohup bash logs/queue_runC_rollouts.sh logs/runC_jobs.txt > logs/queue_runC_rollouts.log 2>&1 &
# For each training ("<job id> <results folder name>", limit 300000): wait until its run folder exists, then queue
# behind the training the rollouts from the save at 260000 and from the final model (300000):
# abrupt-4xCO2, ssp370, ssp370 with CO2 held, with CH4 held; at 300000 also both gases held and aerosol maps held.
cd "$HOME/projects/climatem/thesis" || exit 1
G=$SCRATCH/effect_tests/gas_split/attention_B_noaer
n=0
while read -r job m; do
  [ -z "$job" ] && continue
  until ls -d "$SCRATCH"/results/"$m"/VALID_AUG_100* >/dev/null 2>&1; do
    st=$(sacct -X -n -j "$job" -o State | head -1 | tr -d ' ')
    case "$st" in FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_MEMORY*|NODE_FAIL*) echo "$m: training $job is $st, nothing queued"; continue 2;; esac
    sleep 60
  done
  e=$m/$(basename "$(ls -dt "$SCRATCH"/results/"$m"/VALID_AUG_100* | head -1)")
  for kt in 260000:4x 260000:ssp370 260000:co2fix 260000:ch4fix 300000:4x 300000:ssp370 300000:co2fix 300000:ch4fix 300000:bothfix 300000:frozenaer; do
    k=${kt%%:*}; t=${kt#*:}; extra=""; gpu=l40s
    case $t in
      ssp370) extra="--rollout-scenarios ssp370";;
      co2fix|ch4fix|bothfix) extra="--rollout-scenarios ssp370 --custom-scenario-npz ${G}_$t.npz";;
      frozenaer) extra="--rollout-scenarios ssp370 --freeze-spatial-forcings";;
    esac
    [ $((n % 2)) -eq 1 ] && gpu=rtx8000
    r=$(EXP_ID=$e ITER_ID=$k START_DELAY=$((n * 20)) sbatch --parsable -p long --exclude=cn-c004 --gpus-per-task=$gpu:1 \
          --cpus-per-task=4 --mem=24G -t 1:30:00 -J roC$((k / 1000))k_s${m##*seed}_$t -d afterok:"$job" \
          logs/run_rollout_4xco2.sbatch $extra)
    echo "$r $m $t $k" >> logs/runC_rollout_jobs.txt
    echo "$(date +%H:%M) queued $r $m $t $k ($gpu) after $job"; n=$((n + 1))
  done
done < "$1"
echo "$(date +%H:%M) all rollouts queued"
