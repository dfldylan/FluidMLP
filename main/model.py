import tensorflow as tf
import open3d.ml.tf as ml3d
import numpy as np
from main import config as cfg


def loss(pred, truth):
    return tf.reduce_mean(tf.square(pred - truth))


def pred(model, inputs):
    return model(inputs)


def train(model, data, label, optimizer):
    with tf.GradientTape() as t:
        pred = model(data)
        current_loss = loss(pred, label)
        grads = t.gradient(current_loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
    # model.global_step = model.global_step + 1
    return current_loss


class SlowFluidNet(tf.keras.Model):
    def __init__(self, trainable=True, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # self.global_step = tf.Variable(initial_value=0, dtype=tf.int64, name='global_step')
        self.fluid_fcn0 = tf.keras.layers.Dense(18, input_shape=(None, 9), activation=tf.keras.activations.tanh,
                                                trainable=trainable)
        self.fluid_fcn1 = tf.keras.layers.Dense(9, input_shape=(None, 18), activation=tf.keras.activations.tanh,
                                                trainable=trainable)
        self.fluid_fcn2 = tf.keras.layers.Dense(6, input_shape=(None, 9), activation=tf.keras.activations.tanh,
                                                trainable=trainable)
        self.fluid_fcn3 = tf.keras.layers.Dense(3, input_shape=(None, 6), trainable=trainable)
        self.solid_fcn0 = tf.keras.layers.Dense(18, input_shape=(None, 6), activation=tf.keras.activations.tanh,
                                                trainable=trainable)
        self.solid_fcn1 = tf.keras.layers.Dense(9, input_shape=(None, 18), activation=tf.keras.activations.tanh,
                                                trainable=trainable)
        self.solid_fcn2 = tf.keras.layers.Dense(6, input_shape=(None, 9), activation=tf.keras.activations.tanh,
                                                trainable=trainable)
        self.solid_fcn3 = tf.keras.layers.Dense(3, input_shape=(None, 6), trainable=trainable)

        self.fixed_radius_search = ml3d.layers.FixedRadiusSearch(
            ignore_query_point=self.radius_search_ignore_query_points, return_distances=True)

    def call(self, data, training=None, mask=None):  # [(m1, cp1), (m2, cp2)...]
        mask = data[:, 6] < 0.5
        (neighbors_index, neighbors_row_splits, neighbors_distance) = self.fixed_radius_search(data[:, :3], data[mask, :3], cfg.voxel_size)
        neighbors_feats = tf.gather(params=data, indices=neighbors_index)  # [-1, 7]
        repeats = neighbors_row_splits[1:] - neighbors_row_splits[:-1]
        tile_fluid_feats = tf.repeat(data[:, :6], repeats, axis=0)  # [-1, 6]
        pos_rel = neighbors_feats[:, :3] - tile_fluid_feats[:, :3]
        order = tf.reshape(tf.range(tf.shape(pos_rel)[0]), [-1, 1])
        neighbors_feats = tf.concat((order, pos_rel, tile_fluid_feats[:,3:], neighbors_feats[:, 3:]),axis=1)  # [-1, 11]
        fluid_mask = neighbors_feats[:, 10] < 0.5

        fluid_part = neighbors_feats[fluid_mask, :10]
        fluid_order = fluid_part[:, 0]
        fluid_feats = fluid_part[:, 1:]  # [-1, 9]
        x = self.fluid_fcn0(fluid_feats)
        x = self.fluid_fcn1(x)
        x = self.fluid_fcn2(x)
        x = self.fluid_fcn3(x)
        fluid_pred = tf.concat((fluid_order, x),axis=1)

        solid_part = neighbors_feats[not fluid_mask, :7]
        solid_order = solid_part[:, 0]
        solid_feats = solid_part[:, 1:]  # [-1, 6]
        y = self.solid_fcn0(solid_feats)
        y = self.solid_fcn1(y)
        y = self.solid_fcn2(y)
        y = self.solid_fcn3(y)
        solid_pred = tf.concat((solid_order, y), axis=1)

        pred_all = tf.concat((fluid_pred, solid_pred),axis=0)
        _order = pred_all[:, 0]
        pred_argsort = tf.argsort(_order)
        pred_sorted = tf.gather(pred_all[:, 1:], pred_argsort)

        pred = ml3d.ops.reduce_subarrays_sum(pred_sorted, neighbors_row_splits)
        if not cfg.target_vel:
            pred = tf.constant([0, -9.8, 0], shape=[3, ]) + pred  # (3,)

        return pred

    def _each_particle(self, inputs):  # (m1, cp1)
        mask, center_particle = inputs
        center_particle = tf.expand_dims(center_particle, axis=0)  # (1, 6)
        neighbor_particles = self.data[mask]
        t = neighbor_particles[:, :3] - center_particle[:, :3]
        neighbor_particles = tf.concat((t, neighbor_particles[:, 3:]), axis=1)
        fluid_part = neighbor_particles[tf.equal(tf.cast(neighbor_particles[:, 6], tf.int32), tf.constant(0))][:, :6]
        solid_part = neighbor_particles[tf.equal(tf.cast(neighbor_particles[:, 6], tf.int32), tf.constant(1))][:, :3]
        neigh_fluid = tf.concat((fluid_part, tf.tile(center_particle[:, 3:], (tf.shape(fluid_part)[0], 1))),
                                axis=1)  # (-1, 9)
        neigh_solid = tf.concat((solid_part, tf.tile(center_particle[:, 3:], (tf.shape(solid_part)[0], 1))),
                                axis=1)  # (-1, 6)
        x = self.fluid_fcn0(neigh_fluid)
        x = self.fluid_fcn1(x)
        x = self.fluid_fcn2(x)
        x = self.fluid_fcn3(x)
        y = self.solid_fcn0(neigh_solid)
        y = self.solid_fcn1(y)
        y = self.solid_fcn2(y)
        y = self.solid_fcn3(y)
        pred = tf.reduce_sum(tf.concat([x, y], axis=0), axis=0)  # (3,)
        # if acc instead of vel
        if not cfg.target_vel:
            pred = tf.constant([0, -9.8, 0], shape=[3, ]) + pred  # (3,)
        return pred

    @tf.function(experimental_relax_shapes=True)
    def pred(self, fluid_part, solid_part):
        with tf.device('/gpu:0'):
            y = self.solid_fcn0(solid_part)
            y = self.solid_fcn1(y)
            y = self.solid_fcn2(y)
            y = self.solid_fcn3(y)

        with tf.device('/gpu:1'):
            x = self.fluid_fcn0(fluid_part)
            x = self.fluid_fcn1(x)
            x = self.fluid_fcn2(x)
            x = self.fluid_fcn3(x)
        return x, y
