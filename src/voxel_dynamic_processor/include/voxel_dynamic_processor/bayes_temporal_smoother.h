#pragma once

#include <cstddef>
#include <deque>
#include <list>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <Eigen/Core>

namespace vdp
{

struct BtsParams
{
  double alpha_window = 10.0;
  double alpha_min = 0.5;
  double tau_norm = 10.0;
  double beta_max = 0.25;
  double beta_fallback = 0.05;
  double label_threshold = 0.5;
  double prob_eps = 1e-6;

  size_t max_voxels = 200000;
  size_t max_features_per_voxel = 1024;
};

struct BtsObservation
{
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  Eigen::Vector3i key = Eigen::Vector3i::Zero();
  Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
  double p_obs = 0.0;
  std::vector<size_t> feature_ids;
};

struct BtsVoxelResult
{
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  Eigen::Vector3i key = Eigen::Vector3i::Zero();
  Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
  double p_obs = 0.0;
  double posterior = 0.0;
  int label = 0;
  size_t n_obs = 0;
  double t_last = -1.0;
  double alpha = 0.0;
  double beta = 0.0;
  std::vector<size_t> feature_ids;
};

struct BtsFeatureResult
{
  bool in_voxel = false;
  int label = 0;
  double posterior = 0.0;
  Eigen::Vector3i key = Eigen::Vector3i::Zero();
};

class BayesTemporalSmoother
{
public:

  explicit BayesTemporalSmoother(const BtsParams &params = BtsParams());

  void processFrame(double timestamp, double residual_var_sq,
                    const std::vector<BtsObservation> &observations);

  const BtsParams &params() const { return params_; }
  double lastTimestamp() const { return last_timestamp_; }
  double sigma2() const { return sigma2_; }
  double beta() const { return beta_; }

  const std::vector<BtsVoxelResult> &updatedVoxels() const { return updated_voxels_; }
  size_t nDynamicUpdated() const { return n_dynamic_updated_; }
  size_t nStoredVoxels() const { return store_.size(); }

  const BtsFeatureResult *featureResult(size_t feature_id) const;

  bool lookupVoxel(const Eigen::Vector3i &key, BtsVoxelResult &out) const;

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

  struct VoxelState
  {
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    double posterior = 0.0;
    size_t n_obs = 0;
    double t_last = -1.0;
    std::deque<double> p_hist;
    std::deque<size_t> feats;
    std::unordered_set<size_t> feat_set;
    std::list<VoxelKey>::iterator lru;
  };

  typedef std::unordered_map<VoxelKey, VoxelState, VoxelKeyHash> Store;

  void touch(Store::iterator it);
  void addFeature(VoxelState &st, size_t feature_id);

  BtsParams params_;
  double last_timestamp_ = -1.0;
  double sigma2_ = -1.0;
  double beta_ = 0.0;

  Store store_;
  std::list<VoxelKey> lru_;

  std::vector<BtsVoxelResult> updated_voxels_;
  std::unordered_map<size_t, BtsFeatureResult> feature_map_;
  size_t n_dynamic_updated_ = 0;
};

}
