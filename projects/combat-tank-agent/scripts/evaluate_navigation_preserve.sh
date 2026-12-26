#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
shopt -s failglob
base="checkpoints/official-pipeline-selfplay/official_pipeline_selfplay_250000_steps.zip"
stamp="$(date +%Y%m%d_%H%M%S)"
output_dir="logs/navigation_preserve_selection_${stamp}"

mkdir -p "$output_dir"

evaluate_one() {
  local role="$1"
  local model="$2"
  local label
  label="$(basename "$model" .zip)"

  for opponent in random baseline; do
    local log="$output_dir/${role}_${label}_${opponent}.log"
    local args=(
      --model "$model"
      --role "$role"
      --games-per-role 3
      --max-steps 8000
      --seed 93026
      --device cuda
      --deterministic
    )
    if [[ "$opponent" == "baseline" ]]; then
      args+=(--opponent-model "$base" --opponent-device cpu)
    fi
    printf '\n===== %s role=%s opponent=%s =====\n' "$label" "$role" "$opponent" | tee "$log"
    python -m src.evaluate_official_ppo "${args[@]}" | tee -a "$log"
  done
}

evaluate_one first_0 checkpoints/official-pipeline-exploration/official_pipeline_exploration_200000_steps.zip
for model in checkpoints/official-navigation-preserve-first/*.zip; do
  evaluate_one first_0 "$model"
done

evaluate_one second_0 checkpoints/official-pipeline-second-role/official_pipeline_second_role_275000_steps.zip
for model in checkpoints/official-navigation-preserve-second/*.zip; do
  evaluate_one second_0 "$model"
done

printf '%s\n' "$output_dir" > logs/navigation_preserve_selection_last_run.txt
printf '\nNavigation-preserving candidate screening finished: %s\n' "$output_dir"
