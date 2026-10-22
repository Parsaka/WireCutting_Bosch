# Predictive Maintenance for Industrial Wire Cutting (BOSCH)

Unsupervised anomaly detection on torque time series from an industrial wire-cutting process, to find unusual cutting behaviour that may point to failures or maintenance needs.

**Project page:** https://parsa-kamali.de/projects/bosch-predictive-maintenance.php

## Approaches compared
- **Distance-based clustering:** Dynamic Time Warping (DTW / FastDTW) distances between torque curves, clustered with k-means; outliers flagged as anomalies.
- **Reconstruction-based detection:** a VAE-LSTM autoencoder trained on normal curves; high reconstruction error marks an anomaly.
- LSTM experiments and exploratory analysis of the torque signals.

## Repository contents
| File | Description |
|---|---|
| `bosch.ipynb` | Data loading and exploratory analysis of torque signals |
| `DTW autoencoder_k_mean (1).ipynb` | DTW distances, autoencoder and k-means clustering |
| `ltsm.ipynb` | LSTM experiments |
| `model.ipynb` | VAE-LSTM anomaly detection model |
| `playground2.ipynb` | Scratch experiments |

## Tech stack
Python, Jupyter, NumPy, pandas, fastdtw, tslearn/sktime, scikit-learn, statsmodels, TensorFlow and PyTorch, matplotlib

## Data
The industrial torque data is not public and is not included in this repository.
