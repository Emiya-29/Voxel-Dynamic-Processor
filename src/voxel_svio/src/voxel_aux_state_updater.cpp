
#include "voxel_aux_state_updater.h"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace
{

double clamp01(double x)
{
  return std::max(0.0, std::min(1.0, x));
}

}

VoxelAuxStateUpdater::VoxelAuxStateUpdater(const VoxelAuxParams &params, double voxel_size)
  : params_(params), voxel_size_(voxel_size)
{
  if (!(voxel_size_ > 0.0))
    voxel_size_ = 0.5;
  if (!(params_.tau_s < params_.tau_d))
  {
    params_.tau_d = 0.5;
    params_.tau_s = 0.2;
  }
  if (params_.n_consec < 1)
    params_.n_consec = 1;
  if (!(params_.tau_timeout > 0.0))
    params_.tau_timeout = 2.0;
  if (!(params_.eps > 0.0))
    params_.eps = 1e-3;
}

bool VoxelAuxStateUpdater::classify(const Eigen::Vector3d &pos, double &scale) const
{
  scale = 1.0;
  if (!bts_)
    return false;

  vdp::BtsVoxelResult vx;
  if (!bts_->lookupVoxel(Eigen::Vector3i(toKey(pos).x, toKey(pos).y, toKey(pos).z), vx))
    return false;

  double p_d = clamp01(vx.posterior);
  if (vx.t_last >= 0.0 && now_ >= 0.0 && now_ - vx.t_last > params_.tau_timeout)
    p_d = 0.0;

  if (p_d > params_.tau_d)
  {
    ++n_drop_meas_;
    return true;
  }

  const Key key = toKey(pos);
  const auto it = recs_.find(key);
  if (it != recs_.end() && it->second.gate_active)
  {
    if (it->second.sta_cnt < static_cast<int>(params_.n_consec))
    {
      ++n_drop_meas_;
      return true;
    }
  }

  scale = 1.0 / (1.0 - p_d + params_.eps);
  if (scale > 1.0 + 1e-9)
    ++n_scale_meas_;
  return false;
}

void VoxelAuxStateUpdater::processFrame(double timestamp,
                                        const std::vector<vdp::BtsVoxelResult> &updated,
                                        std::vector<size_t> &features_to_delete)
{
  now_ = timestamp;
  n_removed_ = 0;
  std::unordered_set<size_t> to_delete;

  for (const vdp::BtsVoxelResult &vx : updated)
  {
    Key key{vx.key.x(), vx.key.y(), vx.key.z()};
    VoxelRec &rec = recs_[key];
    rec.t_last = vx.t_last;
    rec.p_d = clamp01(vx.posterior);
    if (rec.p_d < params_.tau_s)
    {
      rec.sta_cnt++;
      if (rec.sta_cnt >= static_cast<int>(params_.n_consec))
        rec.gate_active = false;
    }
    else
    {
      rec.sta_cnt = 0;
    }
  }

  for (const vdp::BtsVoxelResult &vx : updated)
  {
    const bool fresh = (vx.t_last < 0.0) || (timestamp - vx.t_last) < params_.tau_timeout;
    if (vx.posterior > params_.tau_d && vx.n_obs > params_.n_consec && fresh)
    {
      Key key{vx.key.x(), vx.key.y(), vx.key.z()};
      recs_[key].gate_active = true;
      for (const size_t fid : vx.feature_ids)
        to_delete.insert(fid);
    }
  }

  auto it = recs_.begin();
  while (it != recs_.end())
  {
    const VoxelRec &rec = it->second;
    if (rec.t_last >= 0.0 && timestamp - rec.t_last > params_.tau_timeout)
      it = recs_.erase(it);
    else
      it++;
  }

  n_gate_active_ = 0;
  for (const auto &kv : recs_)
    if (kv.second.gate_active)
      n_gate_active_++;

  features_to_delete.clear();
  features_to_delete.insert(features_to_delete.end(), to_delete.begin(), to_delete.end());
  n_removed_ = features_to_delete.size();
}
