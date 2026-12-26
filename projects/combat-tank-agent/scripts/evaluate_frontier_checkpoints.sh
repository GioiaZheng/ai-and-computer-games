#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

models=(
  checkpoints/official-maze-frontier/official_maze_frontier_304440_steps.zip
  checkpoints/official-maze-frontier/official_maze_frontier_454434_steps.zip
  checkpoints/official-maze-frontier/official_maze_frontier_604428_steps.zip
  checkpoints/official-maze-frontier/final_model.zip
)

for model in "${models[@]}"; do
  echo
  echo "=== $model ==="
  python -m src.evaluate_navigation \
    --model "$model" \
    --games-per-role 1 \
    --seed 200830 \
    --device cuda \
    --deterministic
done
