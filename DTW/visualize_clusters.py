import pandas as pd
import matplotlib.pyplot as plt


file_path = './data/torques_only.parquet'
clusters_file_path = './clusters/clusters.csv'

torques = pd.read_parquet(file_path, engine='fastparquet')  # You can use 'fastparquet' as well
clusters = pd.read_csv(clusters_file_path)

# start_torque = 0
# end_torque = 1000


# torques = torques.iloc[start_torque:end_torque]

torques_with_labels = torques.merge(clusters, left_index=True, right_on='cut_num')


'''
    # Creating plots
plt.figure(figsize=(15, 6))


for num in range(0,end_torque - start_torque):
    #print(num)
    plt.plot(torques.iloc[num,0:1668].values, linestyle='-', color='b', alpha=0.01)

plt.show()
'''
unique_labels = torques_with_labels['labels'].unique()

# Plotting torques for each unique label
for label in unique_labels:
    label_data = torques_with_labels[torques_with_labels['labels'] == label]

    plt.figure(figsize=(15, 6))
    for index, row in label_data.iterrows():
        plt.plot(row.iloc[:1668].values, linestyle='-', color='b', alpha=0.01)

    plt.title(f'Torques for label {label}')
    plt.xlabel('Torque Index')
    plt.ylabel('Torque Value')
    plt.show()