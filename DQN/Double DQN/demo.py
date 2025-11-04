import gymnasium as gym
import numpy as np
import tensorflow as tf
from collections import deque
import cv2
import ale_py


# 和训练时一致的预处理
def preprocess(obs):
    obs = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
    obs = cv2.resize(obs, (84, 84), interpolation=cv2.INTER_AREA)
    obs = obs.astype(np.float32) / 255.0
    return obs

def build_q_network(n_actions):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(84, 84, 4)),
        tf.keras.layers.Conv2D(32, 8, strides=4, activation='relu'),
        tf.keras.layers.Conv2D(64, 4, strides=2, activation='relu'),
        tf.keras.layers.Conv2D(64, 3, strides=1, activation='relu'),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(512, activation='relu'),
        tf.keras.layers.Dense(n_actions)
    ])
    return model

# ----------- 推理评估代码 -----------

env = gym.make("ALE/Asterix-v5", render_mode="human")  # human可直接窗口演示
n_actions = env.action_space.n

# 加载训练好的模型参数
online_net = build_q_network(n_actions)
online_net.load_weights("double_dqn_asterix_tf.weights.h5")  # 或使用 model.h5

num_episodes = 5   # 跑5局演示
for ep in range(num_episodes):
    obs, _ = env.reset()
    stacked_frames = deque([preprocess(obs)] * 4, maxlen=4)
    state = np.stack(stacked_frames, axis=2)
    done = False
    ep_reward = 0
    while not done:
        state_input = np.expand_dims(state, axis=0)
        q_values = online_net(state_input)
        action = int(tf.argmax(q_values[0]).numpy())  # 只选Q最大的动作（epsilon=0）
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        frame = preprocess(next_obs)
        stacked_frames.append(frame)
        state = np.stack(stacked_frames, axis=2)
        ep_reward += reward
    print(f"Episode {ep+1}: Score={ep_reward}")

env.close()