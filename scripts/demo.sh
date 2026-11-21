#!/usr/bin/env bash
# Start the simulator and agent tool service. Commands come from the high-level agent.
set -euo pipefail
cd "$(dirname "$0")/.."
data=${HOUSE_DATA:-/media/msc-auto/HDD/Harroldx/household_moma}
bash scripts/start.sh "$@"
ep=$(cat "$data/active-run")
for ((i=0;i<200;i++)); do
  if [[ -S "$ep/plant.sock" && -S "$ep/slam.sock" ]]; then break; fi
  if ! docker ps -q --filter "name=$(basename "$ep")-sim" | grep -q .; then echo "See $ep/plant.log";exit 1;fi
  sleep 2
done
[[ -S "$ep/plant.sock" && -S "$ep/slam.sock" ]]
args=()
if [[ $# -gt 0 ]]; then [[ "$1" == --spawn ]]; args=(--prior "$2" "$3" "$4"); fi
bash scripts/services.sh "${args[@]}"
for ((i=0;i<100;i++)); do
  if [[ -S "$ep/vision.sock" && -S "$ep/agent.sock" ]]; then
    PYTHONPATH=$PWD "$data/vision/bin/python" scripts/skill.py '{"skill":"status"}';exit
  fi
  sleep 1
done
echo "Skill services failed; see $ep" >&2
exit 1
