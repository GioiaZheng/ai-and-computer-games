#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results


python -m src.watch_match \
  --agent ppo \
  --model checkpoints/official-all18-overnight-near/official_all18_near_804420_steps.zip \
  --action-set all \
  --opponent random \
  --role first_0 \
  --device cuda
