#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base="checkpoints/official-pipeline-selfplay/official_pipeline_selfplay_250000_steps.zip"
stamp="$(date +%Y%m%d_%H%M%S)"
output_dir="logs/candidate_selection_${stamp}"

mkdir -p "$output_dir"

evaluate_candidate() {
    local label="$1"
    local role="$2"
    local model="$3"
    local opponent="$4"
    local log="$output_dir/${role}_${label}_${opponent}.log"

    printf '\n===== %s role=%s opponent=%s =====\n' "$label" "$role" "$opponent" | tee "$log"
    if [[ "$opponent" == "baseline" ]]; then
        python -m src.evaluate_official_ppo \
            --model "$model" \
            --role "$role" \
            --games-per-role 3 \
            --max-steps 8000 \
            --seed 210826 \
            --device cuda \
            --opponent-model "$base" \
            --opponent-device cpu | tee -a "$log"
    else
        python -m src.evaluate_official_ppo \
            --model "$model" \
            --role "$role" \
            --games-per-role 3 \
            --max-steps 8000 \
            --seed 210826 \
            --device cuda | tee -a "$log"
    fi
}

first_candidates=(
    "base|$base"
    "exploit|checkpoints/overnight-balanced-exploit/final_model.zip"
    "diverse|checkpoints/overnight-balanced-diverse/final_model.zip"
    "first_specialist|checkpoints/overnight-first-role/final_model.zip"
)

second_candidates=(
    "base|$base"
    "exploit|checkpoints/overnight-balanced-exploit/final_model.zip"
    "diverse|checkpoints/overnight-balanced-diverse/final_model.zip"
    "second_specialist|checkpoints/overnight-second-role/final_model.zip"
)

for entry in "${first_candidates[@]}"; do
    IFS='|' read -r label model <<< "$entry"
    evaluate_candidate "$label" "first_0" "$model" "random"
    evaluate_candidate "$label" "first_0" "$model" "baseline"
done

for entry in "${second_candidates[@]}"; do
    IFS='|' read -r label model <<< "$entry"
    evaluate_candidate "$label" "second_0" "$model" "random"
    evaluate_candidate "$label" "second_0" "$model" "baseline"
done

printf '%s\n' "$output_dir" > logs/candidate_selection_last_run.txt
printf '\nCandidate screening finished. Logs: %s\n' "$output_dir"
