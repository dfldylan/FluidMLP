import tensorflow as tf


class Model(tf.keras.Model):
    def __init__(self, mlp_units, mlp_back_units, trainable=True, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mlp_list = []
        for mlp_cell in mlp_units:
            self.mlp_list.append(tf.keras.layers.Dense(mlp_cell, activation=tf.keras.activations.tanh,
                                                       trainable=trainable))
        self.mlp_back_list = []
        for mlp_cell in mlp_back_units:
            self.mlp_back_list.append(tf.keras.layers.Dense(mlp_cell, activation=tf.keras.activations.tanh,
                                                            trainable=trainable))

        self.last_fcn = tf.keras.layers.Dense(3, activation=None, trainable=trainable)

    def pred(self, inputs):  # [N, 7]
        feature_mlp = inputs
        for mlp in self.mlp_list:
            feature_mlp = mlp(feature_mlp)

        # [N, final]
        feature_scene = tf.reduce_sum(feature_mlp, axis=0, keepdims=True)  # [1, final]
        neighbor_feature = tf.tile(feature_scene, (tf.shape(feature_mlp)[0], 1)) - feature_mlp

        fluid_mask = inputs[:, 6] > 0
        fluid_pos = inputs[fluid_mask, :3]
        fluid_pure_feature = neighbor_feature[fluid_mask]
        for mlp in self.mlp_back_list:
            fluid_pure_feature = mlp(tf.concat((fluid_pos, fluid_pure_feature), axis=1))

        pred = self.last_fcn(fluid_pure_feature) + [0, -9.8, 0]
        return pred

    def loss(self, pred, truth):
        return tf.reduce_mean(tf.square(pred - truth))

    def train(self, inputs, outputs, optimizer):
        with tf.GradientTape() as t:
            pred = self.pred(inputs)
            current_loss = self.loss(pred, outputs)
            grads = t.gradient(current_loss, self.trainable_variables)
            optimizer.apply_gradients(zip(grads, self.trainable_variables))
        return current_loss
