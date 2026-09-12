#include "voxel_dynamic_processor/spatial_probability_regularization.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>

namespace vdp
{

namespace
{

class Dinic
{
public:

  explicit Dinic(int n) : g_(static_cast<std::size_t>(n)) {}

  void addEdge(int u, int v, double cap, double rev_cap = 0.0)
  {
    Edge a{v, static_cast<int>(g_[static_cast<std::size_t>(v)].size()), cap};
    Edge b{u, static_cast<int>(g_[static_cast<std::size_t>(u)].size()), rev_cap};
    g_[static_cast<std::size_t>(u)].push_back(a);
    g_[static_cast<std::size_t>(v)].push_back(b);
  }

  double maxflow(int s, int t)
  {
    double flow = 0.0;
    while (bfs(s, t))
    {
      ptr_.assign(g_.size(), 0);
      double f = 0.0;
      while ((f = dfs(s, t, std::numeric_limits<double>::infinity())) > kEps)
        flow += f;
    }
    return flow;
  }

  std::vector<char> minCutSide(int s)
  {
    std::vector<char> vis(g_.size(), 0);
    std::queue<int> q;
    vis[static_cast<std::size_t>(s)] = 1;
    q.push(s);
    while (!q.empty())
    {
      const int u = q.front();
      q.pop();
      for (const Edge &e : g_[static_cast<std::size_t>(u)])
      {
        if (!vis[static_cast<std::size_t>(e.to)] && e.cap > kEps)
        {
          vis[static_cast<std::size_t>(e.to)] = 1;
          q.push(e.to);
        }
      }
    }
    return vis;
  }

private:

  struct Edge
  {
    int to;
    int rev;
    double cap;
  };

  bool bfs(int s, int t)
  {
    level_.assign(g_.size(), -1);
    std::queue<int> q;
    level_[static_cast<std::size_t>(s)] = 0;
    q.push(s);
    while (!q.empty())
    {
      const int u = q.front();
      q.pop();
      for (const Edge &e : g_[static_cast<std::size_t>(u)])
      {
        if (level_[static_cast<std::size_t>(e.to)] < 0 && e.cap > kEps)
        {
          level_[static_cast<std::size_t>(e.to)] = level_[static_cast<std::size_t>(u)] + 1;
          q.push(e.to);
        }
      }
    }
    return level_[static_cast<std::size_t>(t)] >= 0;
  }

  double dfs(int u, int t, double f)
  {
    if (u == t)
      return f;
    std::size_t &i = ptr_[static_cast<std::size_t>(u)];
    const std::size_t size = g_[static_cast<std::size_t>(u)].size();
    for (; i < size; ++i)
    {
      Edge &e = g_[static_cast<std::size_t>(u)][i];
      if (e.cap > kEps && level_[static_cast<std::size_t>(e.to)] == level_[static_cast<std::size_t>(u)] + 1)
      {
        const double pushed = dfs(e.to, t, std::min(f, e.cap));
        if (pushed > kEps)
        {
          e.cap -= pushed;
          g_[static_cast<std::size_t>(e.to)][static_cast<std::size_t>(e.rev)].cap += pushed;
          return pushed;
        }
      }
    }
    return 0.0;
  }

  static constexpr double kEps = 1e-9;

  std::vector<std::vector<Edge>> g_;
  std::vector<int> level_;
  std::vector<std::size_t> ptr_;
};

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

}

SpatialProbabilityRegularization::SpatialProbabilityRegularization(const SprmParams &params) : params_(params)
{
  if (!(params_.voxel_size > 0.0))
    params_.voxel_size = 0.5;
  const double wsum = params_.w_cur + params_.w_spa + params_.w_tmp;
  if (!(wsum > 0.0))
  {
    params_.w_cur = 0.5;
    params_.w_spa = 0.25;
    params_.w_tmp = 0.25;
  }
  if (!(params_.tau_low > 0.0))
    params_.tau_low = 0.2;
  if (!(params_.lambda > 0.0))
    params_.lambda = 1.0;
  if (!(params_.sigma_s2 > 0.0))
    params_.sigma_s2 = 0.01;
}

void SpatialProbabilityRegularization::processFrame(double timestamp,
                                                    const std::vector<SprmObservation> &observations)
{
  last_timestamp_ = timestamp;
  voxel_results_.clear();
  feature_results_.clear();
  n_candidates_ = 0;
  n_dynamic_voxels_ = 0;

  const double vs = params_.voxel_size;

  struct Accum
  {
    VoxelKey key{0, 0, 0};
    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    Eigen::Vector2d flow_sum = Eigen::Vector2d::Zero();
    double p_sum = 0.0;
    std::size_t n = 0;
    std::vector<size_t> fids;
  };
  std::vector<Accum> accs;
  accs.reserve(observations.size());
  std::unordered_map<VoxelKey, int, VoxelKeyHash> key_idx;

  for (const SprmObservation &obs : observations)
  {
    const double p = std::max(0.0, std::min(1.0, obs.p_dynamic));
    const VoxelKey key{static_cast<int>(std::floor(obs.position.x() / vs)),
                       static_cast<int>(std::floor(obs.position.y() / vs)),
                       static_cast<int>(std::floor(obs.position.z() / vs))};
    const auto it = key_idx.find(key);
    int idx = 0;
    if (it == key_idx.end())
    {
      idx = static_cast<int>(accs.size());
      key_idx.emplace(key, idx);
      accs.emplace_back();
      accs.back().key = key;
    }
    else
    {
      idx = it->second;
    }
    Accum &a = accs[static_cast<std::size_t>(idx)];
    a.centroid += obs.position;
    a.flow_sum += obs.flow;
    a.p_sum += p;
    a.n++;
    a.fids.push_back(obs.feature_id);
  }

  const int n_vox = static_cast<int>(accs.size());
  voxel_results_.resize(static_cast<std::size_t>(n_vox));

  for (int i = 0; i < n_vox; ++i)
  {
    const Accum &a = accs[static_cast<std::size_t>(i)];
    SprmVoxelResult &r = voxel_results_[static_cast<std::size_t>(i)];
    r.key = Eigen::Vector3i(a.key.x, a.key.y, a.key.z);
    r.centroid = a.centroid / static_cast<double>(a.n);
    r.n_features = a.n;
    r.p_init = a.p_sum / static_cast<double>(a.n);
    r.motion_x = a.flow_sum.x() / static_cast<double>(a.n);
    r.motion_y = a.flow_sum.y() / static_cast<double>(a.n);
    r.feature_ids = a.fids;
  }

  const int kDirs[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
  for (int i = 0; i < n_vox; ++i)
  {
    const Accum &a = accs[static_cast<std::size_t>(i)];
    const double p_init = voxel_results_[static_cast<std::size_t>(i)].p_init;

    double p_old = p_init;
    const auto it_prev = prev_smooth_.find(a.key);
    if (it_prev != prev_smooth_.end())
      p_old = it_prev->second;

    double spa_sum = 0.0;
    int n_spa = 0;
    for (int d = 0; d < 6; ++d)
    {
      const VoxelKey nk{a.key.x + kDirs[d][0], a.key.y + kDirs[d][1], a.key.z + kDirs[d][2]};
      const auto it_nb = key_idx.find(nk);
      if (it_nb != key_idx.end())
      {
        spa_sum += voxel_results_[static_cast<std::size_t>(it_nb->second)].p_init;
        n_spa++;
      }
    }

    double p_smooth = p_init;
    const double denom = params_.w_cur + params_.w_tmp + (n_spa > 0 ? params_.w_spa : 0.0);
    if (denom > 0.0)
    {
      const double spa_mean = (n_spa > 0) ? (spa_sum / static_cast<double>(n_spa)) : 0.0;
      p_smooth = (params_.w_cur * p_init + params_.w_tmp * p_old + (n_spa > 0 ? params_.w_spa * spa_mean : 0.0)) / denom;
    }
    p_smooth = std::max(0.0, std::min(1.0, p_smooth));

    SprmVoxelResult &r = voxel_results_[static_cast<std::size_t>(i)];
    r.p_smooth = p_smooth;
    r.in_graph = p_smooth > params_.tau_low;
    if (r.in_graph)
      n_candidates_++;
  }

  const int s = n_vox;
  const int t = n_vox + 1;
  const double eps = params_.prob_eps;
  const auto clamp_p = [eps](double p) { return std::max(eps, std::min(1.0 - eps, p)); };

  if (n_candidates_ > 0)
  {
    Dinic dinic(n_vox + 2);
    for (int i = 0; i < n_vox; ++i)
    {
      const SprmVoxelResult &r = voxel_results_[static_cast<std::size_t>(i)];
      if (!r.in_graph)
        continue;
      const double p = clamp_p(r.p_smooth);
      dinic.addEdge(s, i, -std::log(1.0 - p));
      dinic.addEdge(i, t, -std::log(p));
    }
    for (int i = 0; i < n_vox; ++i)
    {
      const SprmVoxelResult &ri = voxel_results_[static_cast<std::size_t>(i)];
      if (!ri.in_graph)
        continue;
      const VoxelKey &k = accs[static_cast<std::size_t>(i)].key;
      for (int d = 0; d < 6; ++d)
      {
        const VoxelKey nk{k.x + kDirs[d][0], k.y + kDirs[d][1], k.z + kDirs[d][2]};
        const auto it_nb = key_idx.find(nk);
        if (it_nb == key_idx.end())
          continue;
        const int j = it_nb->second;
        if (j <= i)
          continue;
        const SprmVoxelResult &rj = voxel_results_[static_cast<std::size_t>(j)];
        if (!rj.in_graph)
          continue;
        const double dx = ri.motion_x - rj.motion_x;
        const double dy = ri.motion_y - rj.motion_y;
        const double w = std::exp(-(dx * dx + dy * dy) / params_.sigma_s2);
        if (w <= 1e-12)
          continue;
        const double cap = params_.lambda * w;
        dinic.addEdge(i, j, cap, cap);
      }
    }

    dinic.maxflow(s, t);
    const std::vector<char> side = dinic.minCutSide(s);
    for (int i = 0; i < n_vox; ++i)
    {
      SprmVoxelResult &r = voxel_results_[static_cast<std::size_t>(i)];
      if (!r.in_graph)
        continue;
      r.label = side[static_cast<std::size_t>(i)] ? 1 : 0;
      if (r.label == 1)
        n_dynamic_voxels_++;
    }
  }

  for (int i = 0; i < n_vox; ++i)
  {
    SprmVoxelResult &r = voxel_results_[static_cast<std::size_t>(i)];
    if (!r.in_graph)
      continue;
    const double p = clamp_p(r.p_smooth);
    const double phi_diff = -std::log(p) + std::log(1.0 - p);

    double pair = 0.0;
    const VoxelKey &k = accs[static_cast<std::size_t>(i)].key;
    for (int d = 0; d < 6; ++d)
    {
      const VoxelKey nk{k.x + kDirs[d][0], k.y + kDirs[d][1], k.z + kDirs[d][2]};
      const auto it_nb = key_idx.find(nk);
      if (it_nb == key_idx.end())
        continue;
      const int j = it_nb->second;
      const SprmVoxelResult &rj = voxel_results_[static_cast<std::size_t>(j)];
      if (!rj.in_graph)
        continue;
      const double dx = r.motion_x - rj.motion_x;
      const double dy = r.motion_y - rj.motion_y;
      const double w = std::exp(-(dx * dx + dy * dy) / params_.sigma_s2);
      if (w <= 1e-12)
        continue;
      pair += w * ((rj.label == 1) ? -1.0 : 1.0);
    }
    const double delta_e = phi_diff + params_.lambda * pair;
    r.p_mrf = sigmoid(-delta_e);
  }

  for (const SprmVoxelResult &r : voxel_results_)
  {
    SprmFeatureResult fr;
    fr.in_voxel = true;
    fr.label = r.label;
    fr.p_mrf = r.p_mrf;
    fr.p_smooth = r.p_smooth;
    for (const size_t fid : r.feature_ids)
      feature_results_[fid] = fr;
  }

  prev_smooth_.clear();
  for (int i = 0; i < n_vox; ++i)
    prev_smooth_[accs[static_cast<std::size_t>(i)].key] = voxel_results_[static_cast<std::size_t>(i)].p_smooth;
}

const SprmFeatureResult *SpatialProbabilityRegularization::featureResult(size_t feature_id) const
{
  const auto it = feature_results_.find(feature_id);
  return (it == feature_results_.end()) ? nullptr : &it->second;
}

}
