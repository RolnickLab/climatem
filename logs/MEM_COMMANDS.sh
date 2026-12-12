# 2026-11-26 — forcing-memory runs ("a1", thesis). Same length/plots as the 11-24 A/B2 runs (120k it, ~3 h on an RTX 8000).
# Personal launch notes (paths are mine) — stays in logs/, never committed.
cd ~/projects/climatem/thesis
# B2 + memory: gated attention, 25 tokens (6 lags + mem1y/10y/30y/100y per gas)
CONFIG=single_param_file_condition_attention_B_mem_mila.json sbatch --time=06:00:00 --job-name=attn_Bmem logs/run_attention.sbatch \
    --hp train_params.max_iteration=120000 --hp plot_params.plot_freq=20000 --hp plot_params.print_freq=20000
# baseline (Shan's MLP) + memory: co2_net/ch4_net take 10 values instead of 6
CONFIG=single_param_file_condition_baseline_mem_mila.json sbatch --time=06:00:00 --job-name=base_mem logs/run_attention.sbatch \
    --hp train_params.max_iteration=120000 --hp plot_params.plot_freq=20000 --hp plot_params.print_freq=20000
# If `long` is backed up: add --partition=main --mem=24G (main caps memory; 24G was enough for the A/B2 runs).
# Afterwards, rollouts (4xCO2 default; ssp370 with --rollout-scenarios ssp370), ITER_ID = 120000:
#   EXP_ID=attention_B_mem/<run folder> ITER_ID=120000 sbatch logs/run_rollout_4xco2.sbatch
#   EXP_ID=baseline_mem/<run folder>    ITER_ID=120000 sbatch logs/run_rollout_4xco2.sbatch
# 2026-11-26 23:xx — B2 + memory, seed 2 (user: "go, launch seed 2"); job 11921367, main, 4 CPUs (fits next to nothing else under the cap; starts after the baseline ends)
CONFIG=single_param_file_condition_attention_B_mem_mila.json sbatch --partition=main --cpus-per-task=4 --mem=24G --time=06:00:00 --job-name=attn_Bmem_s2 logs/run_attention.sbatch \
    --hp exp_params.random_seed=2 --hp 'exp_params.exp_path=$SCRATCH/results/attention_B_mem_seed2/' --hp train_params.max_iteration=120000 --hp plot_params.plot_freq=20000 --hp plot_params.print_freq=20000
