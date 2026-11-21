"""Build only the two emNavi nodes used at runtime and the Livox message definitions."""
from pathlib import Path
import shutil
import sys

root, workspace = map(Path, sys.argv[1:])
src = workspace / "src"
src.mkdir(parents=True, exist_ok=True)
livox = src / "livox_ros_driver2"
livox.mkdir(exist_ok=True)
shutil.copytree(root / "src/livox_ros_driver2/msg", livox / "msg", dirs_exist_ok=True)
(livox / "package.xml").write_text("""<package format="2"><name>livox_ros_driver2</name><version>0.0.1</version><description>Simulation messages</description><maintainer email="dev@example.com">Simulation</maintainer><license>MIT</license><buildtool_depend>catkin</buildtool_depend><build_depend>message_generation</build_depend><exec_depend>message_runtime</exec_depend><depend>std_msgs</depend></package>""")
(livox / "CMakeLists.txt").write_text("""cmake_minimum_required(VERSION 3.0)
project(livox_ros_driver2)
find_package(catkin REQUIRED COMPONENTS std_msgs message_generation)
add_message_files(FILES CustomMsg.msg CustomPoint.msg)
generate_messages(DEPENDENCIES std_msgs)
catkin_package(CATKIN_DEPENDS message_runtime std_msgs)
""")
for upstream, target in [("FAST-LIO", "fast_lio"), ("SC-PGO", "pgo")]:
    shutil.copytree(root / "src/FAST_LIO_SLAM" / upstream, src / target, dirs_exist_ok=True)
f = src / "fast_lio/CMakeLists.txt"
f.write_text(f.read_text().replace('SET(CMAKE_BUILD_TYPE "Debug")','set(CMAKE_BUILD_TYPE Release)').replace("fastlio_mapping ${catkin_EXPORTED_TARGETS}", "fastlio_mapping ${catkin_EXPORTED_TARGETS} ${PROJECT_NAME}_generate_messages_cpp"))
pgo = src / "pgo"
p = pgo / "src/laserPosegraphOptimization.cpp"
s = p.read_text().replace("#include <ceres/ceres.h>", "#include <boost/filesystem.hpp>")
a = s.index("    auto unused = system")
b = s.index('nh.param<double>("keyframe_meter_gap"', a)
s = s[:a] + """    boost::filesystem::create_directories(pgScansDirectory);
    """ + s[b:]
s = s.replace("gtSAMgraph.add(gtsam::BetweenFactor<gtsam::Pose3>(prev_node_idx, curr_node_idx, relative_pose, robustLoopNoise)", 'std::cout << "ICP_LOOP_ACCEPTED " << prev_node_idx << " " << curr_node_idx << std::endl;\n                gtSAMgraph.add(gtsam::BetweenFactor<gtsam::Pose3>(prev_node_idx, curr_node_idx, relative_pose, robustLoopNoise)')
s=s.replace("    auto detectResult = scManager.detectLoopClosureID();", """    static size_t last_checked = 0;
    const size_t current = keyframePoses.size();
    if (current == last_checked) return;
    last_checked = current;
    auto detectResult = scManager.detectLoopClosureID();""")
p.write_text(s)
h = pgo / "include/scancontext/Scancontext.h"
h.write_text("\n".join(x for x in h.read_text().splitlines() if "opencv2/" not in x and "cv_bridge/" not in x) + "\n")
(pgo / "CMakeLists.txt").write_text("""cmake_minimum_required(VERSION 3.0)
project(aloam_velodyne)
set(CMAKE_CXX_STANDARD 17)
find_package(catkin REQUIRED COMPONENTS roscpp nav_msgs tf pcl_ros)
find_package(PCL REQUIRED)
find_package(GTSAM REQUIRED)
find_package(OpenMP REQUIRED)
catkin_package()
include_directories(include ${catkin_INCLUDE_DIRS} ${PCL_INCLUDE_DIRS} ${GTSAM_INCLUDE_DIR})
add_executable(alaserPGO src/laserPosegraphOptimization.cpp include/scancontext/Scancontext.cpp)
target_link_libraries(alaserPGO ${catkin_LIBRARIES} ${PCL_LIBRARIES} OpenMP::OpenMP_CXX gtsam)
""")
