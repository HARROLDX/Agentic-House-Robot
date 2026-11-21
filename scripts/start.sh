#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
data=${HOUSE_DATA:-/media/msc-auto/HDD/Harroldx/household_moma}
id="household-$(date +%Y%m%d-%H%M%S)-$$"
ep="$data/runs/$id"
mkdir -p "$ep"/{pgo,kit-data,kit-logs} "$data/cache/kit"
if [[ -n "${HOUSE_GPU_INDEX:-}" ]]; then
  [[ "$HOUSE_GPU_INDEX" =~ ^[0-9]+$ ]] || { echo "HOUSE_GPU_INDEX must be a physical GPU index" >&2; exit 2; }
  gpu=$HOUSE_GPU_INDEX
else
  gpu=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -nk2 | head -1 | cut -d, -f1)
fi
# Independent filming runs own their episode/caches but may share installed read-only assets and build products.
data_mount=( -v "$data:/data" )
if [[ -n "${HOUSE_ASSET_DATA:-}" ]]; then
  [[ -d "$HOUSE_ASSET_DATA/assets" && -d "$HOUSE_ASSET_DATA/build" ]] || { echo "Missing scene assets/build" >&2; exit 2; }
  data_mount=( -v "$HOUSE_ASSET_DATA:/data:ro" )
fi
if [[ -n "${HOUSE_ROOM_PRIORS:-}" ]]; then
  PYTHONPATH="$root" "$data/vision/bin/python" -m household.room_priors "$HOUSE_ROOM_PRIORS" "$ep/room-priors.json"
  touch "$ep/unfamiliar"
fi
scene_name=""
if [[ -n "${HOUSE_SCENE_FILE:-}" ]]; then
 [[ "${HOUSE_SCENARIO:-standard}" == standard && "${HOUSE_OBSERVER:-0}" == 0 ]] || { echo "Custom USD requires standard scenario without the benchmark camera"; exit 2; }
 [[ -f "$HOUSE_SCENE_FILE" ]] || { echo "Missing household USD scene" >&2; exit 2; }
 # Mount the directory so relative USD references resolve in the plant.
 scene_path=$(realpath "$HOUSE_SCENE_FILE")
 scene_name=${scene_path##*/}
 data_mount+=(-v "${scene_path%/*}:/house-scene:ro")
 touch "$ep/unfamiliar"
fi
if [[ "${HOUSE_UNFAMILIAR:-0}" == 1 ]]; then touch "$ep/unfamiliar"; fi
free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
if ((free<10500)); then echo "Only ${free} MiB free on GPU $gpu" >&2; exit 1; fi
for name in sim slam; do
 if docker ps --filter "label=household.project=$root" --filter "label=household.role=$name" -q | grep -q .; then echo "Session active"; exit 1; fi
done
echo "$gpu" > "$ep/gpu"
common=(--rm --network none --label "household.project=$root" --user "$(id -u):$(id -g)" -v "$root:/code:ro" -v "$ep:/episode" "${data_mount[@]}" -e PYTHONPATH=/code -e HOME=/tmp/house-home)
docker run -d --name "$id-slam" --label household.role=slam "${common[@]}" -e ROS_IP=127.0.0.1 -e ROS_MASTER_URI=http://127.0.0.1:11311 --entrypoint bash harrold-household-slam:noetic -c '
 set -e; mkdir -p "$HOME"; source /data/build/slam/devel/setup.bash
 roslaunch /code/slam/house.launch > /episode/slam.log 2>&1 &
 for i in {1..100}; do rosparam list >/dev/null 2>&1 && break; sleep .2; done
 python3 -u /code/slam/bridge.py > /episode/slam-bridge.log 2>&1'
docker run -d --name "$id-sim" --label household.role=sim "${common[@]}" --group-add 1234 --gpus "device=$gpu" \
 -e "HOUSE_SCENE_NAME=$scene_name" -e "HOUSE_OBSERVER=${HOUSE_OBSERVER:-0}" -e "HOUSE_SCENE_SEED=${HOUSE_SCENE_SEED:-}" -e "HOUSE_SCENARIO=${HOUSE_SCENARIO:-standard}" -e ACCEPT_EULA=Y -e NVIDIA_DRIVER_CAPABILITIES=all \
 -v "$data/cache/kit:/isaac-sim/kit/cache" -v "$ep/kit-logs:/isaac-sim/kit/logs" -v "$ep/kit-data:/isaac-sim/kit/data" \
 --entrypoint bash doodle-isaac:5.1-validated -c '
 mkdir -p "$HOME"; export PYTHONPATH=/code:${PYTHONPATH:-}; /isaac-sim/python.sh -u /code/sim/world.py "$@" >/episode/plant.log 2>&1' -- "$@"
printf '%s\n' "$ep" > "$data/active-run"
echo "$ep"
