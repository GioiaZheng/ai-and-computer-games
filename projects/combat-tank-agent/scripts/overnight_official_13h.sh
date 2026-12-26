#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

stamp=$(date +%Y%m%d_%H%M%S)
log_dir="logs/overnight_${stamp}"
mkdir -p "$log_dir"
printf '%s\n' "$log_dir" > logs/overnight_last_run.txt

exec > >(tee -a "$log_dir/master.log") 2>&1

echo "Overnight Combat Tank training started: $(date --iso-8601=seconds)"
echo "Root: $PWD"
echo "Logs: $log_dir"
echo "Base checkpoint: checkpoints/official-pipeline-selfplay/official_pipeline_selfplay_250000_steps.zip"
if [[ ! -f checkpoints/official-pipeline-selfplay/official_pipeline_selfplay_250000_steps.zip ]]; then
  echo "Base checkpoint is missing; stopping."
  exit 1
fi
python --version
python -c "import torch; assert torch.cuda.is_available(), 'CUDA is unavailable'; print('torch=', torch.__version__, 'cuda=', torch.cuda.is_available(), 'gpu=', torch.cuda.get_device_name(0))" || exit 1
if command -v nvidia-smi >/dev/null; then nvidia-smi; fi
python -m pytest -q || exit 1

run_phase() {
  local name="$1"
  local script="$2"
  echo
  echo "===== START $name: $(date --iso-8601=seconds) ====="
  local status=0
  PYTHONUNBUFFERED=1 bash "$script" 2>&1 | tee -a "$log_dir/${name}.log" || status=$?
  echo "===== END $name status=$status: $(date --iso-8601=seconds) ====="
  printf '%s\t%s\t%s\n' "$name" "$status" "$(date --iso-8601=seconds)" >> "$log_dir/phase_status.tsv"
  return "$status"
}

run_phase balanced_exploit scripts/overnight_balanced_exploit.sh
run_phase balanced_diverse scripts/overnight_balanced_diverse.sh
run_phase first_role scripts/overnight_first_role.sh
run_phase second_role scripts/overnight_second_role.sh

echo
echo "Checkpoint inventory:"
find checkpoints/overnight-* -maxdepth 1 -type f -name '*.zip' -printf '%TY-%Tm-%Td %TH:%TM:%TS\t%s bytes\t%p\n' | sort
echo "Overnight Combat Tank training finished: $(date --iso-8601=seconds)"
