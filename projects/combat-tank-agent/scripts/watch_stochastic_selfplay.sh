#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results

python -m src.watch_match \
  --agent ppo \
  --model checkpoints/official-stochastic-selfplay-50k/official_stochastic_selfplay_179442_steps.zip \
  --opponent model \
  --opponent-model checkpoints/official-frozen-selfplay-100k/official_frozen_selfplay_154446_steps.zip \
  --role first_0 \
  --seed 201101 \
  --device cuda \
  --stochastic \
  --action-set fire \
  --scripted-prefix-steps 2024 \
  --opponent-action-set fire \
  --opponent-prefix-steps 2024 \
  --opponent-device cuda \
  --opponent-stochastic
