#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 1 || ! -f "$1" ]]; then
    echo "Usage: bash scripts/evaluate_final_candidates_peer.sh /path/to/agent.py" >&2
    exit 2
fi
peer="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
cd "$(dirname "$0")/.."
stamp="$(date +%Y%m%d_%H%M%S)"
output_dir="logs/final_peer_selection_${stamp}"

mkdir -p "$output_dir"

evaluate_candidate() {
    local label="$1"
    local role="$2"
    local model="$3"
    local log="$output_dir/${role}_${label}.log"

    printf '\n===== %s role=%s =====\n' "$label" "$role" | tee "$log"
    for seed in 410826 410827 410828; do
        python -m src.peer_match_official \
            --model "$model" \
            --our-role "$role" \
            --external-agent "$peer" \
            --seed "$seed" \
            --max-steps 8000 \
            --device cuda | tee -a "$log"
    done
}

base="checkpoints/official-pipeline-selfplay/official_pipeline_selfplay_250000_steps.zip"
evaluate_candidate base first_0 "$base"
evaluate_candidate exploration_champion first_0 \
    checkpoints/official-pipeline-exploration/official_pipeline_exploration_200000_steps.zip
evaluate_candidate base second_0 "$base"
evaluate_candidate old_second_champion second_0 \
    checkpoints/official-pipeline-second-role/official_pipeline_second_role_275000_steps.zip
evaluate_candidate overnight_exploit second_0 \
    checkpoints/overnight-balanced-exploit/final_model.zip

printf '%s\n' "$output_dir" > logs/final_peer_selection_last_run.txt
printf '\nPeer screening finished. Logs: %s\n' "$output_dir"
