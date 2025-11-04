import tensorflow as tf
from tensorflow.keras.layers import Layer
import numpy as np

class NoisyDense(Layer):
    def __init__(self, units, sigma_init=0.5, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.sigma_init = sigma_init

    def build(self, input_shape):
        input_dim = int(input_shape[-1])

        # 可学习参数
        lim = 1 / np.sqrt(input_dim)
        self.mu_weight = self.add_weight(
            shape=(input_dim, self.units),
            initializer=tf.keras.initializers.RandomUniform(-lim, lim),
            trainable=True, name='mu_weight'
        )
        self.sigma_weight = self.add_weight(
            shape=(input_dim, self.units),
            initializer=tf.keras.initializers.Constant(self.sigma_init / np.sqrt(input_dim)),
            trainable=True, name='sigma_weight'
        )
        self.mu_bias = self.add_weight(
            shape=(self.units,),
            initializer=tf.keras.initializers.RandomUniform(-lim, lim),
            trainable=True, name='mu_bias'
        )
        self.sigma_bias = self.add_weight(
            shape=(self.units,),
            initializer=tf.keras.initializers.Constant(self.sigma_init / np.sqrt(self.units)),
            trainable=True, name='sigma_bias'
        )

        super().build(input_shape)

    @staticmethod
    def _f(x):
        # factorized noise: f(e) = sign(e) * sqrt(|e|)
        return tf.sign(x) * tf.sqrt(tf.abs(x))

    def call(self, inputs, training=None):
        inputs = tf.convert_to_tensor(inputs, dtype=self.dtype)

        if training:
            in_dim  = tf.shape(self.mu_weight)[0]
            out_dim = tf.shape(self.mu_weight)[1]
            # 直接在图里生成噪声（纯张量，不用 Variable/assign）
            eps_in  = self._f(tf.random.normal((in_dim,), dtype=self.dtype))
            eps_out = self._f(tf.random.normal((out_dim,), dtype=self.dtype))
            # 外积： [in_dim] x [out_dim] -> [in_dim, out_dim]
            eps_w = tf.einsum('i,j->ij', eps_in, eps_out)
            w = self.mu_weight + self.sigma_weight * eps_w
            b = self.mu_bias   + self.sigma_bias   * eps_out
        else:
            w = self.mu_weight
            b = self.mu_bias

        return tf.matmul(inputs, w) + b