#!/usr/bin/env bash
set -eu
: "${HOUSE_DATA:?Set HOUSE_DATA to the project data directory}"
src="$HOUSE_DATA/vendor/ego/src/EgoPlanner-ROS2/planner"
out="$HOUSE_DATA/build/ego"
mkdir -p "$out"
inc=(-I/usr/include/eigen3 -I"$src/include" -I"$src/plan_manage/include" -I"$src/plan_manage/include/plan_manage" -I"$src/bspline_opt/include" -I"$src/path_searching/include" -I"$src/GridMap2D/include" -I"$src/GridMap2D/include/plan_env")
src_plan="$src/plan_manage/src/planner_interface.cpp"
adapted="$out/planner_interface.cpp"
if [[ ! -f "$adapted" || "$src_plan" -nt "$adapted" || "$(dirname "$0")/adapt.py" -nt "$adapted" ]]; then
    python3 "$(dirname "$0")/adapt.py" "$src_plan" "$adapted"
fi
for file in "$src"/{GridMap2D,bspline_opt,path_searching}/src/*.cpp "$adapted" "$(dirname "$0")/ego.cpp"; do
  obj="$out/$(basename "$file" .cpp).o"
  if [[ ! -f "$obj" || "$file" -nt "$obj" ]]; then
    g++ -std=c++17 -O2 -fPIC "${inc[@]}" -c "$file" -o "$obj"
  fi
done
g++ -shared "$out"/*.o -o "$out/libhousehold_ego.so.tmp"
mv "$out/libhousehold_ego.so.tmp" "$out/libhousehold_ego.so"
