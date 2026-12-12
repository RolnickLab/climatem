#!/bin/bash
# 2026-12-11 early morning — run E: run B (formula + the two extra NorESM runs) with model_params.forcing_response =
# "physics_now": co2 and ch4 are read at this month's value only, no learned shares over the six past values. The
# timing after a co2 change then comes only from the model's own z2 memory (5 months). User 2026-12-11: "yeah try
# those runs". Personal launch notes (paths are mine), never committed.
# 300000 iterations as run C (runs A, B, D showed nothing changes after about 260000). L40S: about 7.7 h.
cd ~/projects/climatem/thesis
: > logs/now_jobs.txt
launch() {  # launch <seed> <partition>
  local seed=$1 part=$2 r
  r=$(CONFIG=single_param_file_condition_attention_B_phys_extra_mila.json sbatch --parsable --partition=$part \
        --exclude=cn-c004 --gpus-per-task=l40s:1 --cpus-per-task=4 --mem=24G --time=12:00:00 --job-name=runE_s$seed \
        logs/run_attention.sbatch --hp exp_params.random_seed=$seed \
        --hp "exp_params.exp_path=\$SCRATCH/results/attention_B_now_extra_seed$seed/" \
        --hp model_params.forcing_response=physics_now \
        --hp train_params.max_iteration=300000 --hp plot_params.save_curves=true)
  echo "$r attention_B_now_extra_seed$seed" >> logs/now_jobs.txt
  echo "$r attention_B_now_extra_seed$seed $part"
}
launch 1 unkillable
launch 2 main
