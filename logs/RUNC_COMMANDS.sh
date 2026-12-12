#!/bin/bash
# 2026-12-10 evening — run C again (Shan's baseline + the two extra NorESM runs), seeds 1 and 2, user: "sure but only
# two seeds". Personal launch notes (paths are mine), never committed.
# The first try (jobs 12156609, 12156613) crashed at about iteration 70000: Shan's config has no upper limit for the
# sparsity penalty weight and it grew to 1e30. This time optim_params.sparsity_mu_max=10000, as in the attention
# configs. 300000 iterations (runs A, B, D showed nothing changes after about 260000). L40S: about 7.7 h.
cd ~/projects/climatem/thesis
: > logs/runC_jobs.txt
launch() {  # launch <seed> <partition>
  local seed=$1 part=$2 r
  r=$(CONFIG=single_param_file_condition_shan_baseline_extra_mila.json sbatch --parsable --partition=$part \
        --gpus-per-task=l40s:1 --cpus-per-task=4 --mem=24G --time=12:00:00 --job-name=runC_s$seed \
        logs/run_attention.sbatch --hp exp_params.random_seed=$seed \
        --hp "exp_params.exp_path=\$SCRATCH/results/shan_baseline_extra_mumax_seed$seed/" \
        --hp train_params.max_iteration=300000 --hp optim_params.sparsity_mu_max=10000 \
        --hp plot_params.save_curves=true)
  echo "$r shan_baseline_extra_mumax_seed$seed" >> logs/runC_jobs.txt
  echo "$r shan_baseline_extra_mumax_seed$seed $part"
}
launch 1 unkillable
launch 2 main
