#!/bin/bash
# Personal: submits the first set of trainings of the 240-month global step on Julien's FaIR data (2026-12-11).
# "big" = a larger attention and head (64 instead of 16 and 8), my addition to see if size is the limit.
cd "$HOME/projects/climatem/thesis"
submit() { NAME=$1 ARGS="$2" sbatch --parsable --job-name="$1" --export=ALL,NAME="$1",ARGS="$2" logs/fair240_train.sbatch; }
if [ -z "${1:-}" ]; then
{
for seed in 1 2; do
  echo "in240_level_s$seed $(submit in240_level_s$seed "--inputs 240 --target level --steps 60000 --seed $seed")"
  echo "in240_change_s$seed $(submit in240_change_s$seed "--inputs 240 --target change --steps 60000 --seed $seed")"
done
echo "old_level_s1 $(submit old_level_s1 "--inputs old --target level --steps 60000 --seed 1")"
echo "old_change_s1 $(submit old_change_s1 "--inputs old --target change --steps 60000 --seed 1")"
echo "in240_level_big_s1 $(submit in240_level_big_s1 "--inputs 240 --target level --steps 60000 --seed 1 --attention-dim 64 --num-hidden 64")"
echo "in240_change_big_s1 $(submit in240_change_big_s1 "--inputs 240 --target change --steps 60000 --seed 1 --attention-dim 64 --num-hidden 64")"
} | tee logs/fair240_jobs.txt
fi

# Second set (my addition, 2026-12-11): the same models trained WITHOUT any fast CO2 change. Only CO2 paths that start
# at the pre-industrial level, and only months whose last 240 months never change by more than 20 ppm within a year.
# This is the situation of the NorESM scenario runs. The tests stay the same (the 4x jump among them).
slow() { NAME=$1 ARGS="$2 --max-yearly-move 20 --no-start-jump" sbatch --parsable --job-name="$1" --export=ALL,NAME="$1",ARGS="$2 --max-yearly-move 20 --no-start-jump" logs/fair240_train.sbatch; }
if [ "${1:-}" = "slow" ]; then
{
echo "in240_level_slow_s1 $(slow in240_level_slow_s1 "--inputs 240 --target level --steps 60000 --seed 1")"
echo "in240_change_slow_s1 $(slow in240_change_slow_s1 "--inputs 240 --target change --steps 60000 --seed 1")"
echo "old_level_slow_s1 $(slow old_level_slow_s1 "--inputs old --target level --steps 60000 --seed 1")"
echo "old_change_slow_s1 $(slow old_change_slow_s1 "--inputs old --target change --steps 60000 --seed 1")"
} | tee logs/fair240_jobs_slow.txt
fi

# Third set (my addition, 2026-12-11 evening): a second seed of the four trainings on slow CO2 changes only, because the
# main conclusion (no version gets the jump when trained without fast CO2 changes) stood on one training per version.
if [ "${1:-}" = "slow2" ]; then
{
echo "in240_level_slow_s2 $(slow in240_level_slow_s2 "--inputs 240 --target level --steps 60000 --seed 2")"
echo "in240_change_slow_s2 $(slow in240_change_slow_s2 "--inputs 240 --target change --steps 60000 --seed 2")"
echo "old_level_slow_s2 $(slow old_level_slow_s2 "--inputs old --target level --steps 60000 --seed 2")"
echo "old_change_slow_s2 $(slow old_change_slow_s2 "--inputs old --target change --steps 60000 --seed 2")"
} | tee logs/fair240_jobs_slow2.txt
fi
