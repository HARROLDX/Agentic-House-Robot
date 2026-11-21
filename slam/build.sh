#!/usr/bin/env bash
set -eu
: "${HOUSE_DATA:?}"
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$HOUSE_DATA/build/slam"
docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
 -v "$root:/code:ro" -v "$HOUSE_DATA:/data" --entrypoint bash harrold-household-slam:noetic -c '
 set -e; source /opt/ros/noetic/setup.bash
 cd /data/build/slam; python3 /code/slam/prepare.py /data/vendor/emnavi "$PWD"
 catkin_make -j2 -DCMAKE_BUILD_TYPE=Release'
