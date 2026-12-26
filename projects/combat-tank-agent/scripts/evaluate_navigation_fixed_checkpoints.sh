#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

models=(
  "checkpoints/official-all18-hit-100k/final_model.zip"
  "checkpoints/official-navigation-fixed/navigation_bc.zip"
  "checkpoints/official-navigation-fixed/official_navigation_fixed_254442_steps.zip"
  "checkpoints/official-navigation-fixed/official_navigation_fixed_404436_steps.zip"
  "checkpoints/official-navigation-fixed/official_navigation_fixed_504432_steps.zip"
  "checkpoints/official-navigation-fixed/official_navigation_fixed_604428_steps.zip"
  "checkpoints/official-navigation-fixed/official_navigation_fixed_704424_steps.zip"
  "checkpoints/official-navigation-fixed/final_model.zip"
)

for model in "${models[@]}"; do
  echo
  echo "=== $model ==="
  python -m src.evaluate_navigation \
    --model "$model" \
    --action-set all \
    --games-per-role 1 \
    --seed 200834 \
    --device cuda \
    --deterministic
done
