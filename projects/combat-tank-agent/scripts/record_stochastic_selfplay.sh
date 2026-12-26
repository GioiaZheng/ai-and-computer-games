#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results

python -m src.record_match \
  --model checkpoints/official-mixed-adaptive-50k/best_model.zip \
  --opponent-model checkpoints/official-adaptive-selfplay-25k/final_model.zip \
  --output results/mixed_adaptive_278376_preview.gif \
  --role first_0 \
  --seed 291101 \
  --device cuda \
  --action-set fire \
  --opponent-action-set fire \
  --scripted-prefix-steps 2024 \
  --max-steps 3224 \
  --frame-stride 4
