# Voxel Dynamic Processor

## Hyperparameters

| Symbol | Parameter | Description | Value |
|--------|-----------|-------------|-------|
| σ² | Observation Noise Variance | Observation noise variance | 1.0 |
| w_cur | Current Weight | Current weight | 0.5 |
| w_spa | Spatial Consistency Weight | Spatial consistency weight | 0.25 |
| w_tmp | Temporal Weight | Temporal weight | 0.25 |
| λ | Balance Weight | Balance weight | 1 |
| τ_low | Lower Bound of Graph | Lower bound of graph | 0.2 |
| τ_norm | Normalization Bound | Normalization bound | 10 |
| τ_d | Dynamic Determination Bound | Dynamic determination bound | 0.8 |
| σ_s | Motion Vector Consistency Bound | Motion vector consistency bound | 0.1 |
| η | Forgetting Factor | Forgetting factor | 0.7 |

## Algorithm Flow

1. **Voxel Map Construction**: Build voxel map from point cloud data
2. **Temporal Residual Test (TRT)**: Detect dynamic voxels using temporal residual test
3. **Spatial Probabilistic Regularization Module (SPRM)**: Apply spatial smoothing 
4. **Bayesian Temporal Smoother (BTS)**: Apply temporal filtering 
5. **Adaptive Covariance Assignment**: Assign adaptive covariance based on voxel dynamic probability

## Acknowledgements

This project is developed on top of [Voxel-SVIO](https://github.com/ZikangYuan/voxel_svio)

thank the authors for making their code publicly available. 


