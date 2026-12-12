#!/bin/bash
# 2026-12-09 night — runs A-D ("ct1"), seeds 1 and 2. Personal launch notes (paths are mine), never committed.
# A = attention + gates + the two extra NorESM runs          (attention_B_extra)
# B = A + the CO2/CH4 formula with learned strengths         (attention_B_phys_extra)
# C = Shan's baseline + the two extra runs                   (shan_baseline_extra)
# D = B without the extra runs                               (attention_B_phys)
# User: "lets try 300000 ... if 300000 is not enough we'll just do more". A finished training cannot be continued
# (only the model is saved, not the penalty weights), so the limit is 400000 and the save at 300000 is tested as
# soon as it exists (logs/queue_ct1_rollouts.sh). Cancel the trainings then if 300000 is enough.
# Pinned to L40S (0.093 s/iteration: 300000 in about 7.7 h, 400000 in about 10.3 h).
cd ~/projects/climatem/thesis
: > logs/ct1_jobs.txt
launch() {  # launch <config name part> <seed> <partition>
  local name=$1 seed=$2 part=$3
  local r
  r=$(CONFIG=single_param_file_condition_${name}_mila.json sbatch --parsable --partition=$part --gpus-per-task=l40s:1 \
        --cpus-per-task=4 --mem=24G --time=16:00:00 --job-name=ct1_${name}_s$seed logs/run_attention.sbatch \
        --hp exp_params.random_seed=$seed --hp "exp_params.exp_path=\$SCRATCH/results/${name}_seed$seed/" \
        --hp train_params.max_iteration=400000 --hp plot_params.save_curves=true)
  echo "$r ${name}_seed$seed" >> logs/ct1_jobs.txt
  echo "$r ${name}_seed$seed $part"
}
launch attention_B_extra      1 unkillable
launch attention_B_phys_extra 1 main
launch shan_baseline_extra    1 main
launch attention_B_phys       1 long
launch attention_B_extra      2 long
launch attention_B_phys_extra 2 long
launch shan_baseline_extra    2 long
launch attention_B_phys       2 long
