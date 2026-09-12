#pragma once

#include <cstddef>
#include <unordered_map>
#include <vector>

#include <Eigen/Core>

#include <voxel_dynamic_processor/bayes_temporal_smoother.h>

struct VoxelAuxParams
{
  double tau_d = 0.5;
  double tau_s = 0.2;
  size_t n_consec = 5;
  double tau_timeout = 2.0;
  double eps = 1e-3;
};

class VoxelAuxStateUpdater
{
public:

  VoxelAuxStateUpdater(const VoxelAuxParams &params, double voxel_size);

  void setBts(const vdp::BayesTemporalSmoother *bts) { bts_ = bts; }

  bool classify(const Eigen::Vector3d &pos, double &scale) const;

  void processFrame(double timestamp, const std::vector<vdp::BtsVoxelResult> &updated,
                    std::vector<size_t> &features_to_delete);

  const VoxelAuxParams &params() const { return params_; }

  size_t nGateActive() const { return n_gate_active_; }
  size_t nRemovedThisFrame() const { return n_removed_; }

  size_t drainDropCounters() { size_t v = n_drop_meas_; n_drop_meas_ = 0; return v; }
  size_t drainScaleCounters() { size_t v = n_scale_meas_; n_scale_meas_ = 0; return v; }

private:

  struct Key
  {
    int x, y, z;
    bool operator==(const Key &o) const { return x == o.x && y == o.y && z == o.z; }
  };
  struct KeyHash
  {
    std::size_t operator()(const Key &k) const
    {
      const std::size_t kP1 = 73856093, kP2 = 19349669, kP3 = 83492791;
      return static_cast<std::size_t>(k.x) * kP1 ^
             static_cast<std::size_t>(k.y) * kP2 ^
             static_cast<std::size_t>(k.z) * kP3;
    }
  };

  struct VoxelRec
  {
    double t_last = -1.0;
    double p_d = 0.0;
    int sta_cnt = 0;
    bool gate_active = false;
  };

  Key toKey(const Eigen::Vector3d &pos) const
  {
    const double vs = voxel_size_;
    return Key{static_cast<int>(std::floor(pos.x() / vs)),
               static_cast<int>(std::floor(pos.y() / vs)),
               static_cast<int>(std::floor(pos.z() / vs))};
  }

  VoxelAuxParams params_;
  double voxel_size_ = 0.5;
  const vdp::BayesTemporalSmoother *bts_ = nullptr;

  std::unordered_map<Key, VoxelRec, KeyHash> recs_;
  double now_ = -1.0;
  size_t n_gate_active_ = 0;
  size_t n_removed_ = 0;

  mutable size_t n_drop_meas_ = 0;
  mutable size_t n_scale_meas_ = 0;
};
