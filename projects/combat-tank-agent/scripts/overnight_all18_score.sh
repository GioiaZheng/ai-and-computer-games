#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results

mkdir -p results/logs \
  checkpoints/official-all18-overnight-near \
  checkpoints/official-all18-overnight-full

timestamp="$(date +%Y%m%d_%H%M%S)"
teacher="checkpoints/official-mixed-adaptive-50k/best_model.zip"

# Stage 1: finish part of the maze route with the scripted curriculum, then
# learn close-range scoring against a varied opponent mixture.
PYTHONUNBUFFERED=1 python -m src.train_ppo \
  --load-model checkpoints/official-all18-hit-100k/final_model.zip \
  --action-set all \
  --opponent mixed \
  --opponent-model "$teacher" \
  --opponent-action-set fire \
  --opponent-prefix-steps 2024 \
  --opponent-device cpu \
  --opponent-stochastic \
  --scripted-prefix-steps 1200 \
  --reward-shaping \
  --shaping-scale 0.005 \
  --timesteps 2000000 \
  --n-envs 6 \
  --vec-env subproc \
  --n-steps 1024 \
  --batch-size 256 \
  --n-epochs 4 \
  --learning-rate 0.00005 \
  --gamma 0.99 \
  --clip-range 0.1 \
  --entropy-coefficient 0.015 \
  --checkpoint-frequency 100000 \
  --checkpoint-directory checkpoints/official-all18-overnight-near \
  --output checkpoints/official-all18-overnight-near/final_model \
  --run-name official_all18_near \
  --seed 190828 \
  --device cuda \
  2>&1 | tee "results/logs/all18_near_${timestamp}.log"

# Stage 2: remove learner navigation assistance and train the complete official
# maze match. Every 100k-step checkpoint remains available for selection.
PYTHONUNBUFFERED=1 python -m src.train_ppo \
  --load-model checkpoints/official-all18-overnight-near/final_model.zip \
  --action-set all \
  --opponent mixed \
  --opponent-model "$teacher" \
  --opponent-action-set fire \
  --opponent-prefix-steps 2024 \
  --opponent-device cpu \
  --opponent-stochastic \
  --reward-shaping \
  --shaping-scale 0.003 \
  --timesteps 2000000 \
  --n-envs 6 \
  --vec-env subproc \
  --n-steps 1024 \
  --batch-size 256 \
  --n-epochs 4 \
  --learning-rate 0.00003 \
  --gamma 0.99 \
  --clip-range 0.1 \
  --entropy-coefficient 0.01 \
  --checkpoint-frequency 100000 \
  --checkpoint-directory checkpoints/official-all18-overnight-full \
  --output checkpoints/official-all18-overnight-full/final_model \
  --run-name official_all18_full \
  --seed 190829 \
  --device cuda \
  2>&1 | tee "results/logs/all18_full_${timestamp}.log"

echo "Offline overnight training finished."
