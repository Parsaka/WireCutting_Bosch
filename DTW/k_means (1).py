import sktime
import numpy as np
import pandas as pd
import os
import time
from datetime import datetime

start_time = time.time()
human_readable_time = datetime.fromtimestamp(start_time).strftime('%Y-%m-%d %H:%M:%S')
print(f"Started at: {human_readable_time}")

from sktime.clustering.k_means import TimeSeriesKMeans
# from sktime.clustering.k_shapes import TimeSeriesKShapes

from sktime.distances import dtw_distance

# working with the range of torques
start_torque = 0
end_torque = 44974

# Define the clustering model

model = TimeSeriesKMeans(n_clusters=7, random_state=42, metric=dtw_distance,
                         distance_params={'window': 0.025},
                         verbose=True,
                         max_iter=30,
                         n_init=3
                         )
'''
model = TimeSeriesKShapes(n_clusters=3,
                          random_state=42,
                          n_init=5,
                          max_iter=30,
                          tol=0.01,
                          verbose=True
                          )
'''

file_path = './data/torques_only.parquet'

# Load the Parquet file into a DataFrame
torques = pd.read_parquet(file_path, engine='fastparquet')  # You can use 'fastparquet' as well



torques = torques.iloc[start_torque:end_torque, 0:834]

# Display the first few rows of the DataFrame
print(torques.shape)

time_series_array = torques.to_numpy().reshape(torques.shape[0], 1, torques.shape[1])

# Define the clustering model
# model = TimeSeriesKMeans(n_clusters=3, random_state=42)

# Fit the model
model.fit(time_series_array)

# Predict cluster labels for each time series
labels = model.predict(time_series_array)

# Add the cluster labels to the DataFrame
result = pd.DataFrame()
result['labels'] = labels
result['cut_num'] = range(start_torque, end_torque)

#import ace_tools as tools; tools.display_dataframe_to_user(name="Torques Clustering", dataframe=torques)

# Display the clustered DataFrame

output_folder = "clusters"
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

clusters_file_path = os.path.join(output_folder, "clusters.csv")
result.to_csv(clusters_file_path, index=False)

model.save(path="k_mean_7clus")

print(f"Cluster labels saved to {clusters_file_path}")

end_time = time.time()

# Print the execution time
execution_time = end_time - start_time
print(f"Script execution time: {execution_time} seconds")