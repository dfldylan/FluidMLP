import tensorflow as tf


class Model(tf.keras.Model):
    def __init__(self, trainable=True, *args, **kwargs):
        super().__init__(*args, **kwargs)
        mlp_cells_1 = [64, 64, 64, 128, 1024]
        mlp_cells_2 = [256, 128]
        mlp_cells_3 = [512, 256]

        self.mlp_list_1, self.mlp_list_2, self.mlp_list_3 = [], [], []
        for mlp_cell in mlp_cells_1:
            self.mlp_list_1.append(tf.keras.layers.Dense(mlp_cell, activation=tf.keras.activations.tanh,
                                                         trainable=trainable))
        for mlp_cell in mlp_cells_2:
            self.mlp_list_2.append(tf.keras.layers.Dense(mlp_cell, activation=tf.keras.activations.tanh,
                                                         trainable=trainable))

        for mlp_cell in mlp_cells_3:
            self.mlp_list_3.append(tf.keras.layers.Dense(mlp_cell, activation=tf.keras.activations.tanh,
                                                         trainable=trainable))
        self.dropout = tf.keras.layers.Dropout(0.7, trainable=trainable)
        self.last_fcn = tf.keras.layers.Dense(3, activation=None, trainable=trainable)

    def pred(self, feature):  # [N, 7]
        feature_mlp_1 = feature
        for mlp in self.mlp_list_1:
            feature_mlp_1 = mlp(feature_mlp_1)
        # [N, 1024]

        feature_scene = tf.reduce_sum(feature_mlp_1, axis=0, keepdims=True)  # [1, 1024]
        feature_mlp_2 = tf.tile(feature_scene, (tf.shape(feature)[0], 1)) - feature_mlp_1  # [N, 1024]

        for mlp in self.mlp_list_2:
            feature_mlp_2 = mlp(feature_mlp_2)
        # [N, 128]

        fluid_mask = feature[:, 6] > 0
        feature_mlp_3 = tf.concat((feature_mlp_1[fluid_mask], feature_mlp_2[fluid_mask]), axis=1)  # [F, 1024+128]
        for mlp in self.mlp_list_3:
            feature_mlp_3 = mlp(feature_mlp_3)
        # [N, 256]

        pred = self.dropout(feature_mlp_3)
        pred = self.last_fcn(pred) + [0, -9.8, 0]
        return pred, fluid_mask

    def loss(self, pred, truth, fluid_mask):
        return tf.reduce_mean(tf.square(pred - truth[fluid_mask]))

    def train(self, inputs, outputs, optimizer):
        with tf.GradientTape() as t:
            pred, fluid_mask = self.pred(inputs)
            current_loss = self.loss(pred, outputs, fluid_mask)
            grads = t.gradient(current_loss, self.trainable_variables)
            optimizer.apply_gradients(zip(grads, self.trainable_variables))
        return current_loss
