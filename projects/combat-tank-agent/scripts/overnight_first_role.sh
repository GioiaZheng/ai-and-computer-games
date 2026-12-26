#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

BASE=checkpoints/official-pipeline-selfplay/official_pipeline_selfplay_250000_steps.zip

python -m src.train_official_ppo \
  --load-model "$BASE" \
  --timesteps 750000 \
  --n-envs 4 \
  --fixed-role first_0 \
  --n-steps 1024 \
  --batch-size 256 \
  --n-epochs 4 \
  --learning-rate 0.00001 \
  --entropy-coefficient 0.01 \
  --opponent mixed \
  --opponent-model "$BASE" \
  --opponent-model-probability 0.75 \
  --opponent-device cpu \
  --checkpoint-frequency 250000 \
  --checkpoint-directory checkpoints/overnight-first-role \
  --output checkpoints/overnight-first-role/final_model \
  --run-name overnight_first_role \
  --seed 88301 \
  --device cuda
