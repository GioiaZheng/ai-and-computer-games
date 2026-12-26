#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

BASE=checkpoints/official-pipeline-selfplay/official_pipeline_selfplay_250000_steps.zip

python -m src.train_official_ppo \
  --load-model "$BASE" \
  --timesteps 1500000 \
  --n-envs 4 \
  --n-steps 1024 \
  --batch-size 256 \
  --n-epochs 4 \
  --learning-rate 0.00001 \
  --entropy-coefficient 0.02 \
  --opponent mixed \
  --opponent-model "$BASE" \
  --opponent-model-probability 0.65 \
  --opponent-device cpu \
  --checkpoint-frequency 250000 \
  --checkpoint-directory checkpoints/overnight-balanced-diverse \
  --output checkpoints/overnight-balanced-diverse/final_model \
  --run-name overnight_balanced_diverse \
  --seed 88201 \
  --device cuda
