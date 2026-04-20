#pragma once

#include <iostream>
#include <vector>
#include <map>
#include <unordered_map>
#include <Eigen/Core>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include "mapPoint.h"
#include "state.h"
#include "frame.h"

class voxelDynamicProcessor
{
public:
    voxelDynamicProcessor();
    
    void buildVoxelMap(voxelHashMap &voxel_map, double voxel_size);
    
    void rayCastVoxels(const Eigen::Matrix4d &T_GtoC, const Eigen::Matrix3d &K, 
                      int width, int height, double voxel_size, 
                      voxelHashMap &voxel_map, 
                      std::unordered_map<voxel, bool> &observed_voxels);
    
    void buildVoxelNeighborhoodGraph(const std::unordered_map<voxel, bool> &observed_voxels, 
                                    voxelHashMap &voxel_map, 
                                    std::map<voxel, std::vector<voxel>> &neighborhood_graph);
    
    void detectDynamicVoxelsTRT(voxelHashMap &voxel_map, 
                               std::shared_ptr<state> state_ptr, 
                               const std::unordered_map<voxel, bool> &observed_voxels);
    
    void build6NeighborhoodGraph(const std::unordered_map<voxel, bool> &observed_voxels, 
                                std::map<voxel, std::vector<voxel>> &neighborhood_graph);
    
    
    void spatialProbabilisticRegularization(voxelHashMap &voxel_map, 
                             const std::map<voxel, std::vector<voxel>> &neighborhood_graph);
    
    
    void bayesianTemporalSmoother(voxelHashMap &voxel_map, double timestamp);
    

    void assignAdaptiveCovariance(voxelHashMap &voxel_map, 
                                std::vector<std::shared_ptr<mapPoint>> &map_points);
    
    
    std::vector<voxel> get6Neighbors(const voxel &vox);
    
    
    void computeVoxelMotionVectors(voxelHashMap &voxel_map, std::shared_ptr<state> state_ptr);
    
    
    void graphCutOptimization(voxelHashMap &voxel_map, 
                             const std::map<voxel, std::vector<voxel>> &neighborhood_graph);
    
    
    double computeReprojectionError(const std::shared_ptr<mapPoint> &map_point, 
                                  std::shared_ptr<state> state_ptr, 
                                  int cam_id);
    
private:
    std::unordered_map<voxel, std::vector<double>> voxel_state_history;
    std::unordered_map<voxel, std::vector<double>> voxel_timestamp_history;
    
    double lambda = 1.0; 
    
    double chi_square_threshold = 3.84; 
    
    double w_curr = 0.5;      
    double w_spa = 0.25;      
    double w_tem = 0.25;      
    double tau_norm = 10.0;    
    double sigma_v = 0.1;      
};