#include "voxel_dynamic_processor/temporal_residual_test.h"

#include <algorithm>
#include <cmath>

namespace vdp
{

namespace
{

double invNormalCdf(double p)
{
  p = std::max(1e-12, std::min(1.0 - 1e-12, p));

  const double a[6] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                       1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00};
  const double b[5] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                       6.680131188771972e+01, -1.328068155288572e+01};
  const double c[6] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                       -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00};
  const double d[4] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
                       3.754408661907416e+00};

  constexpr double kPlow = 0.02425;
  constexpr double kPhigh = 1.0 - kPlow;

  double q = 0.0;
  double r = 0.0;
  double x = 0.0;

  if (p < kPlow)
  {
    q = std::sqrt(-2.0 * std::log(p));
    x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
  }
  else if (p <= kPhigh)
  {
    q = p - 0.5;
    r = q * q;
    x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
        (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
  }
  else
  {
    q = std::sqrt(-2.0 * std::log(1.0 - p));
    x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
  }

  return x;
}

double chiSquareQuantileDf1(double alpha)
{
  const double z = invNormalCdf(1.0 - 0.5 * alpha);
  return z * z;
}

double sigmoid(double x)
{
  if (x >= 0.0)
  {
    const double e = std::exp(-x);
    return 1.0 / (1.0 + e);
  }
  const double e = std::exp(x);
  return e / (1.0 + e);
}

double logit(double p)
{
  p = std::max(1e-9, std::min(1.0 - 1e-9, p));
  return std::log(p / (1.0 - p));
}

}

TemporalResidualTest::TemporalResidualTest(const TrtParams &params) : params_(params)
{
  if (params_.k < 2) params_.k = 2;
  if (params_.alpha <= 0.0 || params_.alpha >= 1.0) params_.alpha = 0.05;
  if (!(params_.tau > 0.0)) params_.tau = chiSquareQuantileDf1(params_.alpha);
  if (!(params_.sigma2 > 0.0)) params_.sigma2 = 1.0;
  if (params_.eta < 0.0) params_.eta = 0.0;
  if (params_.eta > 1.0) params_.eta = 1.0;
  pi_t_ = std::max(1e-9, std::min(1.0 - 1e-9, params_.pi0));
  last_rhat_t_ = pi_t_;
}

TrtFeatureResult TemporalResidualTest::testFeature(size_t feature_id, const std::vector<Eigen::Vector2d> &residuals)
{
  TrtFeatureResult out;
  out.feature_id = feature_id;

  const int n = static_cast<int>(residuals.size());

  if (n < params_.k)
    return out;

  const int k = params_.k;

  Eigen::Vector2d dir = residuals.back();
  double dir_norm = dir.norm();
  if (dir_norm < 1e-9)
  {
    dir.setZero();
    for (int i = n - k; i < n; ++i)
      dir += residuals[static_cast<size_t>(i)];
    dir_norm = dir.norm();
  }
  if (dir_norm < 1e-9)
    return out;
  dir /= dir_norm;

  std::vector<double> r(static_cast<size_t>(k), 0.0);
  double sum = 0.0;
  for (int i = 0; i < k; ++i)
  {
    r[static_cast<size_t>(i)] = dir.dot(residuals[static_cast<size_t>(n - k + i)]);
    sum += r[static_cast<size_t>(i)];
  }
  const double mean = sum / static_cast<double>(k);

  double ss = 0.0;
  double sp = 0.0;
  for (int i = 0; i < k; ++i)
  {
    const double d0 = r[static_cast<size_t>(i)] - mean;
    ss += d0 * d0;
    if (i < k - 1)
      sp += d0 * (r[static_cast<size_t>(i + 1)] - mean);
  }

  double rho = (ss > 1e-12) ? (sp / ss) : 0.0;
  rho = std::max(-1.0, std::min(1.0, rho));
  double k_eff = static_cast<double>(k) * (1.0 - rho) / (1.0 + rho + 1e-12);
  k_eff = std::max(1.0, std::min(static_cast<double>(k), k_eff));

  const double wald = k_eff * mean * mean / params_.sigma2;
  const bool is_dynamic = wald > params_.tau;

  const double evidence = std::exp(std::min(0.5 * wald, 690.0));

  out.tested = true;
  out.is_dynamic = is_dynamic;
  out.n_obs = k;
  out.mean_residual = mean;
  out.autocorrelation = rho;
  out.k_eff = k_eff;
  out.wald_statistic = wald;
  out.evidence = evidence;
  out.posterior = sigmoid(logit(pi_t_) + 0.5 * wald);

  batch_tested_++;
  total_tested_++;
  if (is_dynamic)
  {
    batch_dynamic_++;
    total_dynamic_++;
  }
  batch_entries_.push_back(BatchEntry{feature_id, is_dynamic, 0.5 * wald, wald, k_eff, mean, rho, k});

  FeatureRecord &rec = records_[feature_id];
  if (!rec.ever_tested)
    records_order_.push_back(feature_id);
  rec.feature_id = feature_id;
  rec.ever_tested = true;
  rec.last_is_dynamic = is_dynamic;
  rec.last_mean_residual = mean;
  rec.last_autocorrelation = rho;
  rec.last_k_eff = k_eff;
  rec.last_wald = wald;
  rec.last_evidence = evidence;
  rec.last_posterior = out.posterior;
  rec.last_residual_var = ss / static_cast<double>(k);
  rec.times_tested++;

  while (records_order_.size() > params_.max_records)
  {
    const size_t victim = records_order_.front();
    records_order_.pop_front();
    records_.erase(victim);
  }

  return out;
}

void TemporalResidualTest::recordObservation(size_t feature_id, const Eigen::Vector3d &position, const Eigen::Vector2d &flow)
{
  FrameObservation obs;
  obs.position = position;
  obs.flow = flow;
  frame_observations_[feature_id] = obs;
}

void TemporalResidualTest::endFrame(double timestamp)
{

  double rhat = last_rhat_t_;
  if (batch_tested_ > 0)
    rhat = static_cast<double>(batch_dynamic_) / static_cast<double>(batch_tested_);
  last_rhat_t_ = rhat;

  pi_t_ = (1.0 - params_.eta) * pi_t_ + params_.eta * rhat;
  pi_t_ = std::max(1e-9, std::min(1.0 - 1e-9, pi_t_));

  for (const BatchEntry &entry : batch_entries_)
  {
    const double posterior = sigmoid(logit(pi_t_) + entry.log_evidence);
    auto it_rec = records_.find(entry.feature_id);
    if (it_rec != records_.end())
    {
      it_rec->second.last_posterior = posterior;
      it_rec->second.last_tested_time = timestamp;
    }
  }

  frame_events_.clear();
  frame_events_.reserve(batch_entries_.size());
  for (const BatchEntry &entry : batch_entries_)
  {
    TrtFrameEvent event;
    event.feature_id = entry.feature_id;
    event.tested = true;
    event.is_dynamic = entry.is_dynamic;
    const auto it_rec = records_.find(entry.feature_id);
    if (it_rec != records_.end())
      event.posterior = it_rec->second.last_posterior;
    const auto it_obs = frame_observations_.find(entry.feature_id);
    if (it_obs != frame_observations_.end())
    {
      event.position = it_obs->second.position;
      event.flow = it_obs->second.flow;
    }
    frame_events_.push_back(event);
  }
  frame_observations_.clear();

  batch_entries_.clear();
  batch_tested_ = 0;
  batch_dynamic_ = 0;
}

std::vector<TrtFrameEvent> TemporalResidualTest::takeFrameEvents()
{
  std::vector<TrtFrameEvent> out;
  out.swap(frame_events_);
  return out;
}

const TemporalResidualTest::FeatureRecord *TemporalResidualTest::getRecord(size_t feature_id) const
{
  const auto it = records_.find(feature_id);
  return (it == records_.end()) ? nullptr : &it->second;
}

}
