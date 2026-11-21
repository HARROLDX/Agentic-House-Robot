#include <plan_manage/planner_interface.h>
#include <algorithm>
#include <vector>

// All positions in metres in the rolling LIO frame. A fresh optimizer for each
// call also prevents the upstream library returning a previous failed plan.
extern "C" int household_plan(const double* xy, int count, double yaw, const double* obs,
                              int num_obs, double* output, int capacity) {
    if (count < 3 || capacity < 2) return 0;
    ego_planner::PlannerInterface planner;
    planner.initParam(0.85, 0.8, 2.);
    planner.initEsdfMap(14, 14, 1, 0.10, Eigen::Vector3d::Zero(), 0.30);
    std::vector<ego_planner::PathPoint> route;
    for (int i = 0; i < count; ++i) {
        route.push_back({float(xy[2*i]), float(xy[2*i+1]), 0, 0});
    }
    auto pose = route.front();
    pose.z = yaw;
    // Keep the rolling map on the same lattice as the global occupancy cells.
    auto grid_center = pose;
    grid_center.x = std::round(pose.x * 10.0) / 10.0;
    grid_center.y = std::round(pose.y * 10.0) / 10.0;
    planner.setGridMap(grid_center);
    planner.setCurrentVehiclePos(pose);
    planner.setPathPoint(route);
    std::vector<ego_planner::ObstacleInfo> obstacles;
    for (int i = 0; i < num_obs; ++i) {
        obstacles.push_back({float(obs[2*i]), float(obs[2*i+1]), 0});
    }
    planner.setObstacles(obstacles);
    planner.makePlan();
    std::vector<ego_planner::PathPoint> trajectory;
    planner.getLocalPlanTrajResults(trajectory);
    if (trajectory.size() > static_cast<size_t>(capacity)) return 0;
    for (size_t i = 0; i < trajectory.size(); ++i) {
        if (!std::isfinite(trajectory[i].x) || !std::isfinite(trajectory[i].y)
            || planner.getInflateOccupancy(trajectory[i])) return 0;
        output[2*i] = trajectory[i].x;
        output[2*i+1] = trajectory[i].y;
    }
    return static_cast<int>(trajectory.size());
}
