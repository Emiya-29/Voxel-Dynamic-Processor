#pragma once

#include <cstddef>
#include <deque>
#include <unordered_map>
#include <vector>

#include <Eigen/Core>

namespace vdp
{

struct TrtParams
{
  int k = 5;
  double alpha = 0.05;
  double tau = 0.0;

  double sigma2 = 1.0;
  double eta = 0.7;
  double pi0 = 0.05;
  size_t cam_id = 0;
  size_t max_records = 200000;
};

struct TrtFeatureResult
{
  size_t feature_id = 0;
  bool tested = false;
  bool is_dynamic = false;
  int n_obs = 0;
  double mean_residual = 0.0;
  double autocorrelation = 0.0;
  double k_eff = 0.0;
  double wald_statistic = 0.0;
  double evidence = 0.0;
  double posterior = 0.0;
};

struct TrtFrameEvent
{
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  size_t feature_id = 0;
  bool tested = false;
  bool is_dynamic = false;
  double posterior = 0.0;
  Eigen::Vector3d position = Eigen::Vector3d::Zero();
  Eigen::Vector2d flow = Eigen::Vector2d::Zero();
};

class TemporalResidualTest
{
public:

  struct FeatureRecord
  {
    size_t feature_id = 0;
    bool ever_tested = false;
    bool last_is_dynamic = false;
    double last_mean_residual = 0.0;
    double last_residual_var = 0.0;

    double last_autocorrelation = 0.0;
    double last_k_eff = 0.0;
    double last_wald = 0.0;
    double last_evidence = 0.0;
    double last_posterior = 0.0;
    double last_tested_time = -1.0;
    size_t times_tested = 0;
  };

  explicit TemporalResidualTest(const TrtParams &params = TrtParams());

  TrtFeatureResult testFeature(size_t feature_id, const std::vector<Eigen::Vector2d> &residuals);

  void recordObservation(size_t feature_id, const Eigen::Vector3d &position, const Eigen::Vector2d &flow);

  void endFrame(double timestamp);

  std::vector<TrtFrameEvent> takeFrameEvents();

  const TrtParams &params() const { return params_; }
  double prior() const { return pi_t_; }
  double lastDynamicRatio() const { return last_rhat_t_; }
  size_t totalTested() const { return total_tested_; }
  size_t totalDynamic() const { return total_dynamic_; }

  const FeatureRecord *getRecord(size_t feature_id) const;

private:

  TrtParams params_;
  double pi_t_;
  double last_rhat_t_;

  size_t batch_tested_ = 0;
  size_t batch_dynamic_ = 0;
  size_t total_tested_ = 0;
  size_t total_dynamic_ = 0;

  struct BatchEntry
  {
    size_t feature_id;
    bool is_dynamic;
    double log_evidence;
    double wald;
    double k_eff;
    double mean_residual;
    double autocorrelation;
    int n_obs;
  };
  std::vector<BatchEntry> batch_entries_;

  struct FrameObservation
  {
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    Eigen::Vector2d flow = Eigen::Vector2d::Zero();
  };
  std::unordered_map<size_t, FrameObservation> frame_observations_;
  std::vector<TrtFrameEvent> frame_events_;

  std::unordered_map<size_t, FeatureRecord> records_;
  std::deque<size_t> records_order_;
};

}
