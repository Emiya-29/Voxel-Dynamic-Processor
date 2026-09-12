#pragma once

#include <cstddef>
#include <unordered_map>
#include <vector>

#include <Eigen/Core>

namespace vdp
{

struct SprmParams
{
  double voxel_size = 0.5;

  double w_cur = 0.5;
  double w_spa = 0.25;
  double w_tmp = 0.25;

  double tau_low = 0.2;
  double lambda = 1.0;
  double sigma_s2 = 0.01;

  double prob_eps = 1e-6;
  size_t cam_id = 0;
};

struct SprmObservation
{
  size_t feature_id = 0;
  Eigen::Vector3d position = Eigen::Vector3d::Zero();
  Eigen::Vector2d flow = Eigen::Vector2d::Zero();

  double p_dynamic = 0.0;
};

struct SprmVoxelResult
{
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  Eigen::Vector3i key = Eigen::Vector3i::Zero();
  Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
  size_t n_features = 0;
  double p_init = 0.0;
  double p_smooth = 0.0;
  double motion_x = 0.0;
  double motion_y = 0.0;
  bool in_graph = false;
  int label = 0;
  double p_mrf = 0.0;
  std::vector<size_t> feature_ids;
};

struct SprmFeatureResult
{
  bool in_voxel = false;
  int label = 0;
  double p_mrf = 0.0;
  double p_smooth = 0.0;
};

class SpatialProbabilityRegularization
{
public:

  explicit SpatialProbabilityRegularization(const SprmParams &params = SprmParams());

  void processFrame(double timestamp, const std::vector<SprmObservation> &observations);

  const SprmParams &params() const { return params_; }
  double lastTimestamp() const { return last_timestamp_; }

  const std::vector<SprmVoxelResult> &voxels() const { return voxel_results_; }
  size_t nCandidates() const { return n_candidates_; }
  size_t nDynamicVoxels() const { return n_dynamic_voxels_; }

  const SprmFeatureResult *featureResult(size_t feature_id) const;

private:

  struct VoxelKey
  {
    int x, y, z;
    bool operator==(const VoxelKey &o) const { return x == o.x && y == o.y && z == o.z; }
  };
  struct VoxelKeyHash
  {
    std::size_t operator()(const VoxelKey &k) const
    {
      const std::size_t kP1 = 73856093, kP2 = 19349669, kP3 = 83492791;
      return static_cast<std::size_t>(k.x) * kP1 ^
             static_cast<std::size_t>(k.y) * kP2 ^
             static_cast<std::size_t>(k.z) * kP3;
    }
  };

  SprmParams params_;

  double last_timestamp_ = -1.0;

  std::unordered_map<VoxelKey, double, VoxelKeyHash> prev_smooth_;

  std::vector<SprmVoxelResult> voxel_results_;
  std::unordered_map<size_t, SprmFeatureResult> feature_results_;
  size_t n_candidates_ = 0;
  size_t n_dynamic_voxels_ = 0;
};

}
