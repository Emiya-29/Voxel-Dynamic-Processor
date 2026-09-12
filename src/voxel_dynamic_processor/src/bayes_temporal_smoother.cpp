#include "voxel_dynamic_processor/bayes_temporal_smoother.h"

#include <algorithm>
#include <cmath>

namespace vdp
{

namespace
{

double clamp01(double x)
{
  return std::max(0.0, std::min(1.0, x));
}

}

BayesTemporalSmoother::BayesTemporalSmoother(const BtsParams &params) : params_(params)
{
  if (!(params_.alpha_window > 1.0))
    params_.alpha_window = 10.0;
  if (params_.alpha_min <= 0.0 || params_.alpha_min >= 1.0)
    params_.alpha_min = 0.5;
  if (!(params_.tau_norm > 0.0))
    params_.tau_norm = 10.0;
  if (params_.beta_max <= 0.0 || params_.beta_max >= 1.0)
    params_.beta_max = 0.25;
  if (params_.beta_fallback <= 0.0 || params_.beta_fallback >= 1.0)
    params_.beta_fallback = 0.05;
  if (params_.label_threshold <= 0.0 || params_.label_threshold >= 1.0)
    params_.label_threshold = 0.5;
  if (!(params_.prob_eps > 0.0))
    params_.prob_eps = 1e-6;
  if (params_.max_voxels == 0)
    params_.max_voxels = 200000;
  if (params_.max_features_per_voxel == 0)
    params_.max_features_per_voxel = 1024;

  if (params_.beta_max >= 1.0 - params_.alpha_min)
    params_.beta_max = 0.5 * (1.0 - params_.alpha_min);
  beta_ = std::min(params_.beta_max, params_.beta_fallback);
}

void BayesTemporalSmoother::touch(Store::iterator it)
{
  VoxelState &st = it->second;
  if (st.lru != lru_.end())
    lru_.erase(st.lru);
  lru_.push_back(it->first);
  st.lru = std::prev(lru_.end());
}

void BayesTemporalSmoother::addFeature(VoxelState &st, size_t feature_id)
{
  if (st.feat_set.count(feature_id))
    return;

  if (st.feats.size() >= params_.max_features_per_voxel)
  {
    const size_t oldest = st.feats.front();
    st.feats.pop_front();
    st.feat_set.erase(oldest);
  }
  st.feats.push_back(feature_id);
  st.feat_set.insert(feature_id);
}

void BayesTemporalSmoother::processFrame(double timestamp, double residual_var_sq,
                                         const std::vector<BtsObservation> &observations)
{
  last_timestamp_ = timestamp;
  updated_voxels_.clear();
  feature_map_.clear();
  n_dynamic_updated_ = 0;

  if (std::isfinite(residual_var_sq) && residual_var_sq >= 0.0)
    sigma2_ = residual_var_sq;
  if (sigma2_ >= 0.0)
    beta_ = std::max(1e-9, std::min(params_.beta_max, sigma2_ / params_.tau_norm));
  else
    beta_ = std::min(params_.beta_max, params_.beta_fallback);

  const double eps = std::max(1e-12, params_.prob_eps);
  const size_t window = static_cast<size_t>(std::max(1.0, params_.alpha_window));

  updated_voxels_.reserve(observations.size());

  for (const BtsObservation &o : observations)
  {
    const VoxelKey key{o.key.x(), o.key.y(), o.key.z()};
    Store::iterator it = store_.find(key);
    const bool is_new = (it == store_.end());

    if (!is_new && it->second.t_last == timestamp)
      continue;

    if (is_new)
    {
      VoxelState st;
      st.centroid = o.centroid;
      lru_.push_back(key);
      st.lru = std::prev(lru_.end());
      it = store_.emplace(key, std::move(st)).first;
    }

    VoxelState &st = it->second;
    touch(it);

    const double p_obs = clamp01(o.p_obs);
    const double obs_l1 = std::max(eps, std::min(1.0 - eps, p_obs));

    double alpha = params_.alpha_min;
    if (!st.p_hist.empty())
    {
      double sum = 0.0;
      for (const double v : st.p_hist)
        sum += v;
      alpha = sum / static_cast<double>(st.p_hist.size());
    }
    alpha = std::max(params_.alpha_min, std::min(1.0 - eps, alpha));
    if (alpha <= beta_)
      alpha = std::min(1.0 - eps, beta_ + 0.05);

    double posterior = 0.0;
    if (is_new)
    {
      posterior = p_obs;
    }
    else
    {
      const double p_prev = clamp01(st.posterior);
      const double p_minus_1 = alpha * p_prev + beta_ * (1.0 - p_prev);
      const double p_minus_0 = 1.0 - p_minus_1;
      const double denom = p_minus_1 * obs_l1 + p_minus_0 * (1.0 - obs_l1);
      posterior = (denom > 1e-300) ? (p_minus_1 * obs_l1) / denom : p_obs;
    }
    posterior = clamp01(posterior);
    const int label = (posterior > params_.label_threshold) ? 1 : 0;

    st.posterior = posterior;
    st.n_obs++;
    st.t_last = timestamp;
    st.centroid = o.centroid;
    st.p_hist.push_back(p_obs);
    while (st.p_hist.size() > window)
      st.p_hist.pop_front();
    for (const size_t fid : o.feature_ids)
      addFeature(st, fid);

    BtsVoxelResult res;
    res.key = o.key;
    res.centroid = st.centroid;
    res.p_obs = p_obs;
    res.posterior = posterior;
    res.label = label;
    res.n_obs = st.n_obs;
    res.t_last = st.t_last;
    res.alpha = alpha;
    res.beta = beta_;
    res.feature_ids.assign(st.feats.begin(), st.feats.end());
    updated_voxels_.push_back(res);
    if (label == 1)
      n_dynamic_updated_++;

    const BtsFeatureResult fr{true, label, posterior, o.key};
    for (const size_t fid : o.feature_ids)
      feature_map_[fid] = fr;
  }

  while (store_.size() > params_.max_voxels)
  {
    const VoxelKey victim = lru_.front();
    lru_.pop_front();
    store_.erase(victim);
  }
}

const BtsFeatureResult *BayesTemporalSmoother::featureResult(size_t feature_id) const
{
  const auto it = feature_map_.find(feature_id);
  return (it == feature_map_.end()) ? nullptr : &it->second;
}

bool BayesTemporalSmoother::lookupVoxel(const Eigen::Vector3i &key, BtsVoxelResult &out) const
{
  const VoxelKey k{key.x(), key.y(), key.z()};
  const auto it = store_.find(k);
  if (it == store_.end())
    return false;

  const VoxelState &st = it->second;
  out.key = key;
  out.centroid = st.centroid;
  out.p_obs = 0.0;
  out.posterior = st.posterior;
  out.label = (st.posterior > params_.label_threshold) ? 1 : 0;
  out.n_obs = st.n_obs;
  out.t_last = st.t_last;
  out.alpha = 0.0;
  out.beta = 0.0;
  out.feature_ids.assign(st.feats.begin(), st.feats.end());
  return true;
}

}
