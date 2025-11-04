import tensorflow as tf
from tensorflow.keras import layers, Model
from NoisyDense import NoisyDense

class DuelingDQN(Model):
    def __init__(self, action_size):
        super().__init__()
        # 卷积层与原DQN一致
        self.conv1 = layers.Conv2D(32, 8, strides=4, activation='relu')
        self.conv2 = layers.Conv2D(64, 4, strides=2, activation='relu')
        self.conv3 = layers.Conv2D(64, 3, strides=1, activation='relu')
        self.flatten = layers.Flatten()

        # Value Stream
        self.value_fc = NoisyDense(512)
        self.value = NoisyDense(1)

        # Advantage Stream
        self.advantage_fc = NoisyDense(512)
        self.advantage = NoisyDense(action_size)

    def call(self, x, training=False):
        x = tf.cast(x, tf.float32) / 255.0  # 归一化
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.flatten(x)

        # Value流
        v = tf.nn.relu(self.value_fc(x, training=training))
        v = self.value(v, training=training)  # shape: [batch, 1]

        # Advantage流
        a = tf.nn.relu(self.advantage_fc(x, training=training))
        a = self.advantage(a, training=training)  # shape: [batch, action_size]

        # 合成Q值（减去均值）
        mean_a = tf.reduce_mean(a, axis=1, keepdims=True)
        q = v + (a - mean_a)  # shape: [batch, action_size]
        return q

    def reset_noise(self):
        # 递归给每个NoisyDense调用reset_noise（如果有多层也可扩展）
        for layer in [self.value_fc, self.value, self.advantage_fc, self.advantage]:
            if isinstance(layer, NoisyDense):
                layer.reset_noise()