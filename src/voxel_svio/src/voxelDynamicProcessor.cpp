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
    for (const auto &observed_voxel : observed_voxels)
    {
        const voxel &vox = observed_voxel.first;
        auto it = voxel_map.find(vox);
        if (it != voxel_map.end())
        {
            voxelBlock &block = const_cast<voxelBlock&>(it->second);
            double total_error = 0.0;
            int point_count = 0;
            
            
            for (const auto &map_point : block.points)
            {
                double error = computeReprojectionError(map_point, state_ptr, map_point->unique_camera_id);
                total_error += error;
                point_count++;
            }
            
            if (point_count > 0)
            {
                double avg_error = total_error / point_count;
                
                
                if (avg_error > chi_square_threshold)
                {
                    block.dynamic_probability = 0.8;
                    block.static_probability = 0.2;
                    block.state = 1;
                }
                else
                {
                    block.dynamic_probability = 0.2;
                    block.static_probability = 0.8;
                    block.state = 0;
                }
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
    for (const auto &entry : neighborhood_graph)
    {
        const voxel &vox = entry.first;
        const std::vector<voxel> &neighbors = entry.second;
        
        auto it = voxel_map.find(vox);
        if (it != voxel_map.end())
        {
            voxelBlock &block = const_cast<voxelBlock&>(it->second);
            double neighbor_static_prob = 0.0;
            int neighbor_count = 0;
            
            for (const auto &neighbor : neighbors)
            {
                auto neighbor_it = voxel_map.find(neighbor);
                if (neighbor_it != voxel_map.end())
                {
                    neighbor_static_prob += neighbor_it->second.static_probability;
                    neighbor_count++;
                }
            }
            
            if (neighbor_count > 0)
            {
                double avg_neighbor_static_prob = neighbor_static_prob / neighbor_count;
                block.static_probability = w_curr * block.static_probability + w_spa * avg_neighbor_static_prob;
                block.dynamic_probability = 1.0 - block.static_probability;
                block.state = block.static_probability > 0.5 ? 0 : 1;
            }
        }
    }
}

void voxelDynamicProcessor::bayesianTemporalSmoother(voxelHashMap &voxel_map, double timestamp)
{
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
        
        
        state_history.push_back(block.static_probability);
        timestamp_history.push_back(timestamp);
        
        
        if (state_history.size() > 10)
        {
            state_history.erase(state_history.begin());
            timestamp_history.erase(timestamp_history.begin());
        }
        
        
        if (state_history.size() > 1)
        {
            double prev_static_prob = state_history[state_history.size() - 2];
            double prev_dynamic_prob = 1.0 - prev_static_prob;
            
            
            double predict_static = prev_static_prob * block.transition_prob[0][0] + prev_dynamic_prob * block.transition_prob[1][0];
            double predict_dynamic = prev_static_prob * block.transition_prob[0][1] + prev_dynamic_prob * block.transition_prob[1][1];
            
            
            double likelihood_static = block.emission_prob[0][0] * block.static_probability + block.emission_prob[1][0] * (1 - block.static_probability);
            double likelihood_dynamic = block.emission_prob[0][1] * block.static_probability + block.emission_prob[1][1] * (1 - block.static_probability);
            
            double posterior_static = predict_static * likelihood_static;
            double posterior_dynamic = predict_dynamic * likelihood_dynamic;
            double norm = posterior_static + posterior_dynamic;
            
            double temporal_prob = posterior_static / norm;
            block.static_probability = w_curr * block.static_probability + w_tem * temporal_prob;
            block.dynamic_probability = 1.0 - block.static_probability;
            block.state = block.static_probability > 0.5 ? 0 : 1;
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

void voxelDynamicProcessor::graphCutOptimization(voxelHashMap &voxel_map, 
                                              const std::map<voxel, std::vector<voxel>> &neighborhood_graph)
{
    
    for (int iter = 0; iter < 5; iter++)
    {
        for (const auto &entry : neighborhood_graph)
        {
            const voxel &vox = entry.first;
            const std::vector<voxel> &neighbors = entry.second;
            
            auto it = voxel_map.find(vox);
            if (it != voxel_map.end())
            {
                voxelBlock &block = const_cast<voxelBlock&>(it->second);
                int static_count = 0;
                int dynamic_count = 0;
                
                for (const auto &neighbor : neighbors)
                {
                    auto neighbor_it = voxel_map.find(neighbor);
                    if (neighbor_it != voxel_map.end())
                    {
                        if (neighbor_it->second.state == 0)
                            static_count++;
                        else
                            dynamic_count++;
                    }
                }
                
                
                if (static_count > dynamic_count)
                {
                    block.state = 0;
                    block.static_probability = 0.8;
                    block.dynamic_probability = 0.2;
                }
                else if (dynamic_count > static_count)
                {
                    block.state = 1;
                    block.static_probability = 0.2;
                    block.dynamic_probability = 0.8;
                }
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
    
    
    Eigen::Vector3d P_G = map_point->getPointXYZ(false);
    
    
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
    
    
    Eigen::Vector2d uv_measured = map_point->uv_normalized.head<2>();
    double error = (uv - uv_measured).norm();
    
    return error;
}