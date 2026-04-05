# Voxel Dynamic Processor

## Hyperparameters

| Parameter | Value | Description | Code Location |
|-----------|-------|-------------|---------------|
| w_curr | 0.5 | Current weight | voxelDynamicProcessor.h |
| w_spa | 0.25 | Spatial consistency weight | voxelDynamicProcessor.h |
| w_tem | 0.25 | Temporal weight | voxelDynamicProcessor.h |
| λ | 1.0 | Balance weight | voxelDynamicProcessor.h |
| τ_low | 0.2 | Lower bound of graph | Multiple locations |
| τ_norm | 10.0 | Normalization bound | voxelDynamicProcessor.h |
| τ_d | 0.8 | Dynamic determination bound | Multiple locations |
| σ_v | 0.1 | Motion vector consistency bound | voxelDynamicProcessor.h |

## Algorithm Flow

1. **Voxel Map Construction**: Build voxel map from point cloud data
2. **Temporal Residual Test (TRT)**: Detect dynamic voxels using temporal residual test
3. **Spatial Probabilistic Regularization Module (SPRM)**: Apply spatial smoothing 
4. **Bayesian Temporal Smoother (BTS)**: Apply temporal filtering 
5. **Adaptive Covariance Assignment**: Assign adaptive covariance based on voxel dynamic probability

