#include "voxelDynamicProcessor.h"
#include "camera.h"
#include "parameters.h"

voxelDynamicProcessor::voxelDynamicProcessor()
{
}

void voxelDynamicProcessor::buildVoxelMap(voxelHashMap &voxel_map, double voxel_size)
{
    for (auto &entry : voxel_map)
    {
        voxelBlock &block = const_cast<voxelBlock&>(entry.second);
        block.dynamic_probability = 0.0;
        block.static_probability = 1.0;
        block.state = 0;
    }
}

void voxelDynamicProcessor::rayCastVoxels(const Eigen::Matrix4d &T_GtoC, const Eigen::Matrix3d &K, 
                                         int width, int height, double voxel_size, 
                                         voxelHashMap &voxel_map, 
                                         std::unordered_map<voxel, bool> &observed_voxels)
{
    observed_voxels.clear();
    
    for (int u = 0; u < width; u += 10) 
    {
        for (int v = 0; v < height; v += 10)
        {
            Eigen::Vector3d ray_dir;
            ray_dir << (u - K(0, 2)) / K(0, 0),
                      (v - K(1, 2)) / K(1, 1),
                      1.0;
            ray_dir.normalize();
            
            Eigen::Vector3d ray_dir_C = ray_dir;
            Eigen::Vector3d ray_dir_G = T_GtoC.block<3, 3>(0, 0) * ray_dir_C;
            Eigen::Vector3d origin_G = T_GtoC.block<3, 1>(0, 3);
            
            double step = voxel_size;
            double max_distance = 50.0; 
            
            for (double t = 0; t < max_distance; t += step)
            {
                Eigen::Vector3d point_G = origin_G + t * ray_dir_G;
                voxel vox = voxel::coordinates(point_G, voxel_size);
                
                if (voxel_map.find(vox) != voxel_map.end())
                {
                    observed_voxels[vox] = true;
                }
            }
        }
    }
}

void voxelDynamicProcessor::buildVoxelNeighborhoodGraph(const std::unordered_map<voxel, bool> &observed_voxels, 
                                                       voxelHashMap &voxel_map, 
                                                       std::map<voxel, std::vector<voxel>> &neighborhood_graph)
{
    neighborhood_graph.clear();
    
    for (const auto &observed_voxel : observed_voxels)
    {
        const voxel &vox = observed_voxel.first;
        std::vector<voxel> neighbors = get6Neighbors(vox);
        
        std::vector<voxel> valid_neighbors;
        for (const auto &neighbor : neighbors)
        {
            if (observed_voxels.find(neighbor) != observed_voxels.end())
            {
                valid_neighbors.push_back(neighbor);
            }
        }
        
        neighborhood_graph[vox] = valid_neighbors;
    }
}

void voxelDynamicProcessor::detectDynamicVoxelsTRT(voxelHashMap &voxel_map, 
                                                  std::shared_ptr<state> state_ptr, 
                                                  const std::unordered_map<voxel, bool> &observed_voxels)
{
    const int k = 5; 
    const double sigma_squared = 1.0; 
    const double alpha = 0.05; 
    const double chi_square_threshold = 3.84; 
    const double tau = sigma_squared * chi_square_threshold;
    
    for (const auto &observed_voxel : observed_voxels)
    {
        const voxel &vox = observed_voxel.first;
        auto it = voxel_map.find(vox);
        if (it != voxel_map.end())
        {
            voxelBlock &block = const_cast<voxelBlock&>(it->second);
            double total_dynamic_prob = 0.0;
            int point_count = 0;
            
            for (const auto &map_point : block.points)
            {
                const std::vector<double> &error_sequence = map_point->reprojection_error_sequence;
                
                if (error_sequence.size() >= k)
                {
                    double sum_error = 0.0;
                    for (int i = error_sequence.size() - k; i < error_sequence.size(); i++)
                    {
                        sum_error += error_sequence[i];
                    }
                    double mean_error = sum_error / k;
                    double T_i = k * mean_error * mean_error;
                    double lambda = exp(T_i / (2 * sigma_squared));
                    double p_i = lambda / (1 + lambda);
                    
                    total_dynamic_prob += p_i;
                    point_count++;
                }
                else
                {
                    total_dynamic_prob += 0.2;
                    point_count++;
                }
            }
            
            if (point_count > 0)
            {
                double avg_dynamic_prob = total_dynamic_prob / point_count;
                block.dynamic_probability = avg_dynamic_prob;
                block.static_probability = 1.0 - avg_dynamic_prob;
                block.state = avg_dynamic_prob > 0.5 ? 1 : 0;
            }
        }
    }
}

void voxelDynamicProcessor::build6NeighborhoodGraph(const std::unordered_map<voxel, bool> &observed_voxels, 
                                                   std::map<voxel, std::vector<voxel>> &neighborhood_graph)
{
    neighborhood_graph.clear();
    
    for (const auto &observed_voxel : observed_voxels)
    {
        const voxel &vox = observed_voxel.first;
        std::vector<voxel> neighbors = get6Neighbors(vox);
        
        std::vector<voxel> valid_neighbors;
        for (const auto &neighbor : neighbors)
        {
            if (observed_voxels.find(neighbor) != observed_voxels.end())
            {
                valid_neighbors.push_back(neighbor);
            }
        }
        
        neighborhood_graph[vox] = valid_neighbors;
    }
}

void voxelDynamicProcessor::spatialProbabilisticRegularization(voxelHashMap &voxel_map, 
                                                const std::map<voxel, std::vector<voxel>> &neighborhood_graph)
{
    std::unordered_map<voxel, double> old_dynamic_probs;
    for (const auto &entry : voxel_map)
    {
        old_dynamic_probs[entry.first] = entry.second.dynamic_probability;
    }
    
    for (const auto &entry : neighborhood_graph)
    {
        const voxel &vox = entry.first;
        const std::vector<voxel> &neighbors = entry.second;
        
        auto it = voxel_map.find(vox);
        if (it != voxel_map.end())
        {
            voxelBlock &block = const_cast<voxelBlock&>(it->second);
            double neighbor_dynamic_prob = 0.0;
            int neighbor_count = 0;
            
            for (const auto &neighbor : neighbors)
            {
                auto neighbor_it = voxel_map.find(neighbor);
                if (neighbor_it != voxel_map.end())
                {
                    neighbor_dynamic_prob += neighbor_it->second.dynamic_probability;
                    neighbor_count++;
                }
            }
            
            if (neighbor_count > 0)
            {
                double avg_neighbor_dynamic_prob = neighbor_dynamic_prob / neighbor_count;
                double old_dynamic_prob = old_dynamic_probs[vox];
                block.dynamic_probability = w_curr * block.dynamic_probability + 
                                          w_spa * avg_neighbor_dynamic_prob + 
                                          w_tem * old_dynamic_prob;
                
                block.dynamic_probability = std::max(0.0, std::min(1.0, block.dynamic_probability));
                block.static_probability = 1.0 - block.dynamic_probability;
                block.state = block.dynamic_probability > 0.5 ? 1 : 0;
            }
        }
    }
}

void voxelDynamicProcessor::bayesianTemporalSmoother(voxelHashMap &voxel_map, double timestamp)
{
    const int k = 5; 
    
    double total_residual = 0.0;
    int residual_count = 0;
    
    for (const auto &entry : voxel_map)
    {
        const voxelBlock &block = entry.second;
        if (block.state == 0) 
        {
            for (const auto &map_point : block.points)
            {
                const std::vector<double> &error_sequence = map_point->reprojection_error_sequence;
                for (double error : error_sequence)
                {
                    total_residual += error * error;
                    residual_count++;
                }
            }
        }
    }
    
    double sigma_squared = residual_count > 0 ? total_residual / residual_count : 0.01;
    double beta = sigma_squared / tau_norm;
    beta = std::min(beta, 0.5); 
    
    for (auto &entry : voxel_map)
    {
        const voxel &vox = entry.first;
        voxelBlock &block = const_cast<voxelBlock&>(entry.second);
        
        if (voxel_state_history.find(vox) == voxel_state_history.end())
        {
            voxel_state_history[vox] = std::vector<double>();
            voxel_timestamp_history[vox] = std::vector<double>();
        }
        
        std::vector<double> &state_history = voxel_state_history[vox];
        std::vector<double> &timestamp_history = voxel_timestamp_history[vox];
        state_history.push_back(block.dynamic_probability);
        timestamp_history.push_back(timestamp);
        
        if (state_history.size() > 10)
        {
            state_history.erase(state_history.begin());
            timestamp_history.erase(timestamp_history.begin());
        }
        
        if (state_history.size() > 1)
        {
            double alpha = 0.9;
            if (block.state == 1) 
            {
                int window_size = std::min(k, static_cast<int>(state_history.size() - 1));
                double sum_prob = 0.0;
                for (int i = state_history.size() - 2; i >= state_history.size() - 1 - window_size && i >= 0; i--)
                {
                    sum_prob += state_history[i];
                }
                alpha = sum_prob / window_size;
                alpha = std::max(0.5, std::min(0.99, alpha)); 
            }
            block.transition_prob[0][0] = 1.0 - beta;
            block.transition_prob[0][1] = beta;
            block.transition_prob[1][0] = 1.0 - alpha;
            block.transition_prob[1][1] = alpha;
            double prev_static_prob = 1.0 - state_history[state_history.size() - 2];
            double prev_dynamic_prob = state_history[state_history.size() - 2];
            double predict_static = prev_static_prob * block.transition_prob[0][0] + prev_dynamic_prob * block.transition_prob[1][0];
            double predict_dynamic = prev_static_prob * block.transition_prob[0][1] + prev_dynamic_prob * block.transition_prob[1][1];
            double likelihood_static = 1.0 - block.dynamic_probability;
            double likelihood_dynamic = block.dynamic_probability;
            double posterior_static = predict_static * likelihood_static;
            double posterior_dynamic = predict_dynamic * likelihood_dynamic;
            double norm = posterior_static + posterior_dynamic;
            double post_static = posterior_static / norm;
            double post_dynamic = posterior_dynamic / norm;
            block.static_probability = post_static;
            block.dynamic_probability = post_dynamic;
            block.state = post_dynamic > 0.5 ? 1 : 0;
            block.last_visit_time = timestamp;
        }
    }
}

void voxelDynamicProcessor::assignAdaptiveCovariance(voxelHashMap &voxel_map, 
                                                   std::vector<std::shared_ptr<mapPoint>> &map_points)
{
    for (auto &map_point : map_points)
    {
        voxel vox(map_point->voxel_idx[0], map_point->voxel_idx[1], map_point->voxel_idx[2]);
        auto it = voxel_map.find(vox);
        
        if (it != voxel_map.end())
        {
            const voxelBlock &block = it->second;
        
            double covariance_scale = 1.0 / (block.static_probability + 0.1); 
            
            covariance_scale = std::min(covariance_scale, tau_norm);
            
            if (block.dynamic_probability > 0.5)
            {
                covariance_scale *= (1.0 + sigma_v);
            }
        }
    }
}

std::vector<voxel> voxelDynamicProcessor::get6Neighbors(const voxel &vox)
{
    std::vector<voxel> neighbors;
    neighbors.reserve(6);
    
    
    neighbors.emplace_back(vox.x + 1, vox.y, vox.z);
    neighbors.emplace_back(vox.x - 1, vox.y, vox.z);
    neighbors.emplace_back(vox.x, vox.y + 1, vox.z);
    neighbors.emplace_back(vox.x, vox.y - 1, vox.z);
    neighbors.emplace_back(vox.x, vox.y, vox.z + 1);
    neighbors.emplace_back(vox.x, vox.y, vox.z - 1);
    
    return neighbors;
}

void voxelDynamicProcessor::computeVoxelMotionVectors(voxelHashMap &voxel_map, std::shared_ptr<state> state_ptr)
{
    double current_timestamp = state_ptr->imu_ptr->getTime();
    
    for (auto &entry : voxel_map)
    {
        voxelBlock &block = const_cast<voxelBlock&>(entry.second);
        Eigen::Vector2d total_motion = Eigen::Vector2d::Zero();
        int count = 0;
        
        for (const auto &map_point : block.points)
        {
            if (map_point->observation_timestamps.size() >= 2)
            {
                double t1 = map_point->observation_timestamps[map_point->observation_timestamps.size() - 1];
                double t0 = map_point->observation_timestamps[map_point->observation_timestamps.size() - 2];                
                auto it1 = state_ptr->clones_imu.find(t1);
                auto it0 = state_ptr->clones_imu.find(t0);
                
                if (it1 != state_ptr->clones_imu.end() && it0 != state_ptr->clones_imu.end())
                {
                    Eigen::Vector3d P_G = map_point->getPointXYZ(false);
                    for (size_t cam_id = 0; cam_id < 2; cam_id++) // Assume stereo camera with 2 cameras
                    {
                        cv::Matx33d K_cv = state_ptr->cam_intrinsics_cameras.at(cam_id)->getK();
                        Eigen::Matrix3d K;
                        K << K_cv(0,0), K_cv(0,1), K_cv(0,2),
                             K_cv(1,0), K_cv(1,1), K_cv(1,2),
                             K_cv(2,0), K_cv(2,1), K_cv(2,2);
                        Eigen::Matrix3d R_ItoC = state_ptr->calib_cam_imu.at(cam_id)->getRot();
                        Eigen::Vector3d t_ItoC = state_ptr->calib_cam_imu.at(cam_id)->getPos();
                        Eigen::Matrix4d T_CtoI;
                        T_CtoI.setIdentity();
                        T_CtoI.block<3, 3>(0, 0) = R_ItoC.transpose();
                        T_CtoI.block<3, 1>(0, 3) = -R_ItoC.transpose() * t_ItoC;                       
                        Eigen::Matrix3d R_GtoI_0 = it0->second->getRot();
                        Eigen::Vector3d p_IinG_0 = it0->second->getPos();
                        Eigen::Matrix4d T_ItoG_0;
                        T_ItoG_0.setIdentity();
                        T_ItoG_0.block<3, 3>(0, 0) = R_GtoI_0;
                        T_ItoG_0.block<3, 1>(0, 3) = p_IinG_0;
                        
                        Eigen::Matrix4d T_CtoG_0 = T_ItoG_0 * T_CtoI;
                        Eigen::Vector3d P_C_0 = T_CtoG_0.block<3, 3>(0, 0) * P_G + T_CtoG_0.block<3, 1>(0, 3);
                        Eigen::Vector2d uv_0;
                        if (P_C_0.z() > 0) {
                            uv_0.x() = K(0, 0) * P_C_0.x() / P_C_0.z() + K(0, 2);
                            uv_0.y() = K(1, 1) * P_C_0.y() / P_C_0.z() + K(1, 2);
                        } else {
                            continue; 
                        }                        
                        Eigen::Matrix3d R_GtoI_1 = it1->second->getRot();
                        Eigen::Vector3d p_IinG_1 = it1->second->getPos();
                        Eigen::Matrix4d T_ItoG_1;
                        T_ItoG_1.setIdentity();
                        T_ItoG_1.block<3, 3>(0, 0) = R_GtoI_1;
                        T_ItoG_1.block<3, 1>(0, 3) = p_IinG_1;
                        
                        Eigen::Matrix4d T_CtoG_1 = T_ItoG_1 * T_CtoI;
                        Eigen::Vector3d P_C_1 = T_CtoG_1.block<3, 3>(0, 0) * P_G + T_CtoG_1.block<3, 1>(0, 3);
                        Eigen::Vector2d uv_1;
                        if (P_C_1.z() > 0) {
                            uv_1.x() = K(0, 0) * P_C_1.x() / P_C_1.z() + K(0, 2);
                            uv_1.y() = K(1, 1) * P_C_1.y() / P_C_1.z() + K(1, 2);
                        } else {
                            continue; 
                        }
                        Eigen::Vector2d motion = uv_1 - uv_0;
                        total_motion += motion;
                        count++;
                    }
                }
            }
        }
        
        if (count > 0)
        {
            block.motion_vector = total_motion / count;
        } else {
            block.motion_vector = Eigen::Vector2d::Random() * 0.1;
        }
    }
}

void voxelDynamicProcessor::graphCutOptimization(voxelHashMap &voxel_map, 
                                              const std::map<voxel, std::vector<voxel>> &neighborhood_graph)
{
    const double sigma_s_squared = 0.01; 
    const double lambda = 1.0; 
    const double tau_low = 0.1; 
    
    std::map<voxel, std::vector<voxel>> filtered_neighborhood_graph;
    for (const auto &entry : neighborhood_graph)
    {
        const voxel &vox = entry.first;
        auto it = voxel_map.find(vox);
        if (it != voxel_map.end() && it->second.dynamic_probability > tau_low)
        {
            filtered_neighborhood_graph[vox] = entry.second;
        }
    }
    
    for (int iter = 0; iter < 5; iter++)
    {
        for (const auto &entry : filtered_neighborhood_graph)
        {
            const voxel &vox = entry.first;
            const std::vector<voxel> &neighbors = entry.second;
            
            auto it = voxel_map.find(vox);
            if (it != voxel_map.end())
            {
                voxelBlock &block = const_cast<voxelBlock&>(it->second);
                double E0 = 0.0; 
                double E1 = 0.0; 
                
                if (block.dynamic_probability > 0 && block.dynamic_probability < 1)
                {
                    E0 = -log(1 - block.dynamic_probability);
                    E1 = -log(block.dynamic_probability);
                }
                else
                {
                    E0 = block.dynamic_probability < 0.5 ? 0.0 : 1e9;
                    E1 = block.dynamic_probability > 0.5 ? 0.0 : 1e9;
                }
                for (const auto &neighbor : neighbors)
                {
                    auto neighbor_it = voxel_map.find(neighbor);
                    if (neighbor_it != voxel_map.end())
                    {
                        double motion_diff = (block.motion_vector - neighbor_it->second.motion_vector).squaredNorm();
                        double w_uv = exp(-motion_diff / sigma_s_squared);
                        
                        if (neighbor_it->second.state == 0)
                        {
                            E1 += lambda * w_uv; 
                        }
                        else
                        {
                            E0 += lambda * w_uv; 
                        }
                    }
                }
                
                if (E0 < E1)
                {
                    block.state = 0;
                }
                else
                {
                    block.state = 1;
                }
                
                double delta_E = E1 - E0;
                block.dynamic_probability = 1.0 / (1.0 + exp(delta_E));
                block.static_probability = 1.0 - block.dynamic_probability;
            }
        }
    }
}

double voxelDynamicProcessor::computeReprojectionError(const std::shared_ptr<mapPoint> &map_point, 
                                                     std::shared_ptr<state> state_ptr, 
                                                     int cam_id)
{
    
    cv::Matx33d K_cv = state_ptr->cam_intrinsics_cameras.at(cam_id)->getK();
    Eigen::Matrix3d K;
    K << K_cv(0,0), K_cv(0,1), K_cv(0,2),
         K_cv(1,0), K_cv(1,1), K_cv(1,2),
         K_cv(2,0), K_cv(2,1), K_cv(2,2);
    
    Eigen::Matrix3d R_ItoC = state_ptr->calib_cam_imu.at(cam_id)->getRot();
    Eigen::Vector3d t_ItoC = state_ptr->calib_cam_imu.at(cam_id)->getPos();
    Eigen::Matrix4d T_CtoI;
    T_CtoI.setIdentity();
    T_CtoI.block<3, 3>(0, 0) = R_ItoC.transpose();
    T_CtoI.block<3, 1>(0, 3) = -R_ItoC.transpose() * t_ItoC;
    Eigen::Matrix3d R_GtoI = state_ptr->imu_ptr->getRot();
    Eigen::Vector3d p_IinG = state_ptr->imu_ptr->getPos();
    Eigen::Matrix4d T_ItoG;
    T_ItoG.setIdentity();
    T_ItoG.block<3, 3>(0, 0) = R_GtoI;
    T_ItoG.block<3, 1>(0, 3) = p_IinG;
    Eigen::Matrix4d T_CtoG = T_ItoG * T_CtoI;
    Eigen::Vector3d P_C = T_CtoG.block<3, 3>(0, 0) * P_G + T_CtoG.block<3, 1>(0, 3);
    Eigen::Vector2d uv;
    uv.x() = K(0, 0) * P_C.x() / P_C.z() + K(0, 2);
    uv.y() = K(1, 1) * P_C.y() / P_C.z() + K(1, 2);
    double error = (uv - uv_measured).norm();
    return error;
}