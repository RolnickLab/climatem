#!/bin/bash
# Personal helper (stays in logs/, never committed). For each of the three per-gas trainings: wait until its run
# folder exists, then queue six rollouts behind it (4xCO2, ssp370, and ssp370 with CO2 held, CH4 held, both held, as is).
cd "$HOME/projects/climatem/thesis"
G=$SCRATCH/effect_tests/gas_split
n=0
while read -r job name part; do
  s=${name#pergas_s}; m=attention_B_noaer_ebm_pergas_seed$s
  until ls -d $SCRATCH/results/$m/VALID_AUG_100* >/dev/null 2>&1; do
    st=$(sacct -X -n -j $job -o State | tr -d ' ')
    case "$st" in FAILED|CANCELLED*|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL) echo "$m: training $job ended as $st, no rollouts queued"; continue 2;; esac
    sleep 60
  done
  e=$m/$(basename $(ls -d $SCRATCH/results/$m/VALID_AUG_100* | head -1))
  for t in 4x ssp370 asis co2fix ch4fix bothfix; do
    n=$((n+1)); extra=""
    [ $t = ssp370 ] && extra="--rollout-scenarios ssp370"
    case $t in asis|co2fix|ch4fix|bothfix) extra="--rollout-scenarios ssp370 --custom-scenario-npz $G/ebm_pergas_$t.npz";; esac
    r=$(EXP_ID=$e ITER_ID=120000 START_DELAY=$((n*45)) sbatch --parsable -p long --cpus-per-task=4 --mem=24G -t 1:00:00 -J pg_s${s}_$t -d afterok:$job logs/run_rollout_4xco2.sbatch $extra)
    echo "$r pg_s${s}_$t after $job" | tee -a logs/pergas_rollout_jobs.txt
  done
done < logs/pergas_jobs.txt
echo "all rollouts queued"
