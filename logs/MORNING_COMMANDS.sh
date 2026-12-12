# Morning of 2026-11-24 — attention runs (thesis). Each ~0.086 s/iteration on an RTX 8000 -> 120k iterations ~ 3 h.
# Baseline for comparison: $SCRATCH/results/shan_baseline/VALID_AUG_100_..._20261123_182446/ (plots every 20k).
cd ~/projects/climatem/thesis
# A: plain attention (weights = implicit graph)
CONFIG=single_param_file_condition_attention_A_mila.json sbatch --time=06:00:00 --job-name=attn_A logs/run_attention.sbatch \
    --hp train_params.max_iteration=120000 --hp plot_params.plot_freq=20000 --hp plot_params.print_freq=20000
# B: attention + gates (L1, coeff 300 — a guess; raise if gates stay ~0.95)
CONFIG=single_param_file_condition_attention_B_mila.json sbatch --time=06:00:00 --job-name=attn_B logs/run_attention.sbatch \
    --hp train_params.max_iteration=120000 --hp plot_params.plot_freq=20000 --hp plot_params.print_freq=20000
# full-length alternative (200k, ~5 h): drop the three --hp overrides.
