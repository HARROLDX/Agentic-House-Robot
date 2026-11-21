#!/usr/bin/env bash
set -euo pipefail
data=${HOUSE_DATA:-/media/msc-auto/HDD/Harroldx/household_moma}
root=$(cd "$(dirname "$0")/.." && pwd)
ep=$(cat "$data/active-run")
id=$(basename "$ep")
[[ "$ep" == "$data/runs/household-"* ]] || exit 2
# A successful control action may still be verifying its final observations.
# Queue a status read behind it before stopping this episode.
if [[ -S "$ep/agent.sock" ]] && tmux has-session -t "=$id-agent" 2>/dev/null; then
  if ! HOUSE_DATA="$data" PYTHONPATH="$root" timeout 1200 "$data/vision/bin/python" "$root/scripts/skill.py" '{"skill":"status"}' >/dev/null; then
    if tmux has-session -t "=$id-agent" 2>/dev/null; then
      echo "Agent did not reach an idle command boundary; services left running." >&2
      exit 1
    fi
  fi
fi
for role in agent vision; do
  if tmux has-session -t "=$id-$role" 2>/dev/null; then tmux kill-session -t "=$id-$role"; fi
done
for role in sim slam; do
  name="$id-$role"
  if [[ "$(docker inspect -f '{{index .Config.Labels "household.project"}}' "$name" 2>/dev/null || true)" == "$root" ]]; then
    docker stop -t 3 "$name" >/dev/null
  fi
done
