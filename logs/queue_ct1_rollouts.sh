#!/bin/bash
# Personal helper (stays in logs/, never committed).
# Usage: nohup bash logs/queue_ct1_rollouts.sh logs/ct1_jobs.txt > logs/queue_ct1_rollouts.log 2>&1 &
# Jobs file lines: "<training job id> <results folder name>". The trainings run to 400000 iterations and save the
# model every 20000. For every training, in parallel:
#   stage 1: as soon as the save at 300000 exists -> rollouts from the saves at 260000 and 300000
#   stage 2: when the training has ended           -> rollouts from the save at 360000 and from the final model (400000)
# Rollouts per save: abrupt-4xCO2, ssp370, ssp370 with CO2 held, ssp370 with CH4 held.
# At 300000 and 400000 also: ssp370 with both gases held, ssp370 with the aerosol maps held.
# Submitted job ids go to logs/ct1_rollout_jobs.txt as "<job> <results folder> <test> <iteration>".
cd "$HOME/projects/climatem/thesis" || exit 1
G=$SCRATCH/effect_tests/gas_split/attention_B_noaer   # CO2 / CH4 held at the first month of ssp370 (same inputs for all models)
OUT=logs/ct1_rollout_jobs.txt
BAD='FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_MEMORY*|NODE_FAIL*|BOOT_FAIL*|DEADLINE*'

submit() {  # submit <exp id> <iteration> <test> <slot> <results folder>
  local e=$1 k=$2 t=$3 slot=$4 m=$5 extra="" gpu=l40s
  case $t in
    4x) extra="";;
    ssp370) extra="--rollout-scenarios ssp370";;
    co2fix|ch4fix|bothfix) extra="--rollout-scenarios ssp370 --custom-scenario-npz ${G}_$t.npz";;
    frozenaer) extra="--rollout-scenarios ssp370 --freeze-spatial-forcings";;
  esac
  [ $((slot % 2)) -eq 1 ] && gpu=rtx8000   # two GPU types, so the rollouts do not all wait in one queue
  local r
  r=$(EXP_ID=$e ITER_ID=$k START_DELAY=$(( (slot % 40) * 15 )) sbatch --parsable -p long --exclude=cn-c004 \
        --gpus-per-task=$gpu:1 --cpus-per-task=4 --mem=24G -t 1:30:00 -J ro$((k / 1000))k_${m}_$t \
        logs/run_rollout_4xco2.sbatch $extra)
  echo "$r $m $t $k" >> "$OUT"
  echo "$(date +%H:%M) queued $r $m $t $k ($gpu)"
}

state() { sacct -X -n -j "$1" -o State | head -1 | tr -d ' '; }

one_training() {  # one_training <job> <results folder> <index>
  local job=$1 m=$2 idx=$3 run e st i
  # stage 1: wait for the save at 300000
  while :; do
    run=$(ls -dt "$SCRATCH"/results/"$m"/VALID_AUG_100* 2>/dev/null | head -1)
    [ -n "$run" ] && [ -f "$run/training_results/model_300000.pth" ] && break
    st=$(state "$job")
    # shellcheck disable=SC2254
    case "$st" in $BAD) echo "$(date +%H:%M) $m: training $job is $st before 300000, nothing queued"; return;; esac
    sleep 120
  done
  sleep 90   # let the save finish writing
  e=$m/$(basename "$run")
  i=0
  for k in 260000 300000; do
    for t in 4x ssp370 co2fix ch4fix; do submit "$e" $k $t $((idx * 10 + i)) "$m"; i=$((i + 1)); done
  done
  for t in bothfix frozenaer; do submit "$e" 300000 $t $((idx * 10 + i)) "$m"; i=$((i + 1)); done
  # stage 2: wait for the end of the training
  while :; do
    st=$(state "$job")
    [ "$st" = COMPLETED ] && break
    # shellcheck disable=SC2254
    case "$st" in $BAD) echo "$(date +%H:%M) $m: training $job ended as $st, no rollouts beyond 300000"; return;; esac
    sleep 120
  done
  i=0
  for k in 360000 400000; do
    for t in 4x ssp370 co2fix ch4fix; do submit "$e" $k $t $((idx * 10 + i)) "$m"; i=$((i + 1)); done
  done
  for t in bothfix frozenaer; do submit "$e" 400000 $t $((idx * 10 + i)) "$m"; i=$((i + 1)); done
  echo "$(date +%H:%M) $m: all rollouts queued"
}

idx=0
while read -r job m; do
  [ -z "$job" ] && continue
  one_training "$job" "$m" "$idx" &
  idx=$((idx + 1))
done < "$1"
wait
echo "$(date +%H:%M) helper finished"
