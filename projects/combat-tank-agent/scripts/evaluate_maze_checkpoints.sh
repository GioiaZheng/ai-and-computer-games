#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

models=(
  checkpoints/official-maze-exploration/official_maze_exploration_304440_steps.zip
  checkpoints/official-maze-exploration/official_maze_exploration_404436_steps.zip
  checkpoints/official-maze-exploration/official_maze_exploration_504432_steps.zip
  checkpoints/official-maze-exploration/final_model.zip
)

for model in "${models[@]}"; do
  echo
  echo "=== $model ==="
  python -m src.evaluate_navigation \
    --model "$model" \
    --games-per-role 1 \
    --seed 200828 \
    --device cuda \
    --deterministic
done
