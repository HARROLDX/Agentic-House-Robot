#!/usr/bin/env bash
set -euo pipefail
: "${HOUSE_DATA:?Set a new or existing task-owned data directory}"
mkdir -p "$HOUSE_DATA"/{assets,models,vendor,runs,cache}
fetch() {
  local name=$1 repo=$2 sha=$3 p="$HOUSE_DATA/vendor/$1"
  if [[ ! -e "$p" ]]; then
    git init -q "$p"
    git -C "$p" fetch --depth=1 "$repo" "$sha"
    git -C "$p" checkout -q --detach FETCH_HEAD
  fi
  [[ "$(git -C "$p" rev-parse HEAD)" == "$sha" ]]
}
fetch emnavi https://github.com/emNavi/Fast-LIO2 5238841a87fa6d22b0a80ded6a9de7b1697b204d
fetch ego https://github.com/JackJu-HIT/Ego-Planner-2D-ROS2 7f5be6d4cee34871e85aa1f15285cfaf17b23877
fetch fetch https://github.com/fetchrobotics/fetch_ros d22b98f6c21577895f4d2e3a8bd54e329083732b
fetch house https://github.com/aws-robotics/aws-robomaker-small-house-world dd44be6205b2e6577bf641300dacc1699cb2ca81
fetch graspnet https://github.com/graspnet/graspnet-baseline 280c215129f759ed8649cb4e89fc5dfee55f4f80
cd "$HOUSE_DATA"
if [[ ! -f assets/006_mustard_bottle/google_16k/textured.obj ]]; then
  curl -fLsS https://ycb-benchmarks.s3.amazonaws.com/data/google/006_mustard_bottle_google_16k.tgz -o assets/mustard.tgz
  tar -xzf assets/mustard.tgz -C assets
fi
if [[ ! -f models/checkpoint-rs.tar ]]; then
  curl -fLsS https://huggingface.co/dgrachev/a2_pretrained/resolve/801483b4210c1d49667ae737ceee7dc97c5c8ddc/checkpoint-rs.tar -o models/checkpoint-rs.tar
fi
echo '60680087c61cba2b6791614fef1519071e294f6dcaf99b3f581bb95f7c51a868  models/checkpoint-rs.tar' | sha256sum -c -
HF_HOME="$HOUSE_DATA/cache/hf" vision/bin/python - <<'PY'
from huggingface_hub import snapshot_download
for repo, rev in [("facebook/sam2.1-hiera-tiny","de431c4043854a71d8101e17995dfe596bf101a5"),("IDEA-Research/grounding-dino-tiny","a2bb814dd30d776dcf7e30523b00659f4f141c71")]:
    snapshot_download(repo,revision=rev,local_dir="models/"+repo.split("/")[1],allow_patterns=["*.json","*.txt","*.safetensors","*.model"])
snapshot_download("Qwen/Qwen3-VL-8B-Instruct", revision="0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
                  local_dir="models/Qwen3-VL-8B-Instruct")
PY
