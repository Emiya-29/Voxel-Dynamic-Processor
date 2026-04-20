#pragma once

// c++ include
#include <iostream>
#include <cmath>

// lib include
#include <Eigen/Core>
#include <tsl/robin_map.h>

#include "utility.h"
#include "state.h"
#include "frame.h"

class mapPoint : public vec
{
public:

  mapPoint();

  size_t feature_id;

  int unique_camera_id = -1;

  int anchor_cam_id = -1;

  double anchor_clone_timestamp = -1;

  bool has_had_anchor_change = false;

  bool should_marg = false;

  int update_fail_count = 0;

  Eigen::Vector3d uv_normalized;

  Eigen::Vector3d uv_normalized_fej;

  float color;

  std::shared_ptr<frame> host_frame;

  short voxel_idx[3];

  std::vector<double> reprojection_error_sequence;
  std::vector<double> observation_timestamps;
  int observation_frequency = 0;

  void update(const Eigen::VectorXd &dx) override;

  Eigen::Matrix<double, 3, 1> getPointXYZ(bool get_fej);

  void setPointXYZ(Eigen::Matrix<double, 3, 1> p_FinG, bool is_fej);
};

struct voxel {

    voxel() = default;

    voxel(short x, short y, short z) : x(x), y(y), z(z) {}

    bool operator==(const voxel &vox) const { return x == vox.x && y == vox.y && z == vox.z; }

    inline bool operator<(const voxel &vox) const {
        return x < vox.x || (x == vox.x && y < vox.y) || (x == vox.x && y == vox.y && z < vox.z);
    }

    inline static voxel coordinates(const Eigen::Vector3d &point, double voxel_size) {
        return {short(floor(point.x() / voxel_size)),
                short(floor(point.y() / voxel_size)),
                short(floor(point.z() / voxel_size))};
    }

    short x;
    short y;
    short z;
};

struct voxelBlock {

    explicit voxelBlock(int num_points_ = 20) : num_points(num_points_) { points.reserve(num_points_); }

    std::vector<std::shared_ptr<mapPoint>> points;

    bool IsFull() const { return num_points <= points.size(); }

    void AddPoint(std::shared_ptr<mapPoint> map_point_ptr)
    {
        points.push_back(map_point_ptr);
        feature_ids.push_back(map_point_ptr->feature_id);
        n_obs++;
    }

    inline int NumPoints() const { return points.size(); }

    inline int Capacity() { return num_points; }

    double last_visit_time = -1;
    
    double dynamic_probability = 0.0; 
    double static_probability = 1.0;  
    int state = 0; 
    
    double transition_prob[2][2] = {{0.95, 0.05}, {0.1, 0.9}}; 
    double emission_prob[2][2] = {{0.9, 0.1}, {0.2, 0.8}};     
    Eigen::Vector2d motion_vector = Eigen::Vector2d::Zero(); 
    int n_obs = 0; 
    std::vector<size_t> feature_ids; 

private:
    int num_points;
};

typedef tsl::robin_map<voxel, voxelBlock> voxelHashMap;

namespace std {

    template<> struct hash<voxel> {
        std::size_t operator()(const voxel &vox) const
        {
            const size_t q1 = 73856093;
            const size_t q2 = 19349669;
            const size_t q3 = 83492791;
            const size_t n = 1000003;
            return ((vox.x * q1) ^ (vox.y * q2) ^ (vox.z * q3)) % n;
        }
    };
}