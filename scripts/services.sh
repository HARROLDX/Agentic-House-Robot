#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
data=${HOUSE_DATA:-/media/msc-auto/HDD/Harroldx/household_moma}
ep=$(cat "$data/active-run")
id=$(basename "$ep")
gpu=$(cat "$ep/gpu")
# Keep inference on the same visible GPU as the plant; bind both services per episode.
for service in vision agent; do
 if tmux has-session -t "=$id-$service" 2>/dev/null; then continue; fi
 if [[ "$service" == vision ]]; then args=(perception/service.py --socket "$ep/vision.sock"); else args=(-m household.robot "$@"); fi
 printf -v invocation '%q ' env "PYTHONPATH=$root" "HOUSE_DATA=$data" "HOUSE_EP=$ep" "HOUSE_SKILL_NAMESPACE=${HOUSE_SKILL_NAMESPACE:-}" "HF_HOME=$data/cache/hf" "CUDA_VISIBLE_DEVICES=$gpu" "$data/vision/bin/python" -u "${args[@]}"
 tmux new-session -d -s "$id-$service" -c "$root" "$invocation > '$ep/$service.log' 2>&1"
done
