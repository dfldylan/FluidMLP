import tensorflow as tf
import pandas as pd
import open3d.ml.tf as ml3d

datasets_path = r'/share/dufeilong/datasets/normal/0/all_particles_1.csv'

data = pd.read_csv(datasets_path).values

pos = data[:, :3]
mask = data[:, 7] < 0.5
fluid_pos = pos[mask]

points = tf.convert_to_tensor(pos)
queries = tf.convert_to_tensor(fluid_pos)

nsearch = ml3d.layers.FixedRadiusSearch(ignore_query_point=True, return_distances=True)
ans = nsearch(points, queries, 0.4)

pass
