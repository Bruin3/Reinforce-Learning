import gymnasium as gym
import numpy as np
import tensorflow as tf
import ale_py
from collections import deque
import random
import cv2
from tqdm import trange
import matplotlib.pyplot as plt

# --- 1. 工具函数 ---
#Atari 游戏的原始图像是 RGB、分辨率高、信息冗余，通常需要灰度化、缩放、归一化
def preprocess(obs):
    obs = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
    obs = cv2.resize(obs, (84, 84), interpolation=cv2.INTER_AREA)
    obs = obs.astype(np.float32) / 255.0
    return obs

#Q网络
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

#
class ReplayBuffer:
    def __init__(self, capacity):
        #使用collections.deque，这是一个高效的双端队列。设置maxlen后，如果超过这个长度，新元素会自动把最老的元素覆盖掉（FIFO机制）
        self.buffer = deque(maxlen=capacity)
    def push(self, *transition):
        #*transition通常表示：state, action, reward, next_state, done（一个五元组），分别对应：当前状态、采取的动作、获得的奖励、下一个状态、是否终止
        self.buffer.append(tuple(transition))
    #从缓冲区随机取batch_size个转移（无放回）
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        #zip(*batch)将批量的五元组按列打包，形成五个tuple，分别对应所有状态、动作、奖励、下个状态、done
        state, action, reward, next_state, done = map(np.array, zip(*batch))
        #返回的是5个数组，分别是所有的state, action, reward, next_state, done
        return state, action, reward, next_state, done
    def __len__(self):
        return len(self.buffer)

def stack_frames(stacked_frames, obs, is_new_episode):
    frame = preprocess(obs)
    if is_new_episode:
        stacked_frames = deque([frame] * 4, maxlen=4)
    else:
        stacked_frames.append(frame)
    stacked_state = np.stack(stacked_frames, axis=2)  # shape: (84, 84, 4)
    return stacked_state, stacked_frames

# --- 2. 主训练过程 ---
def train_double_dqn():
    env = gym.make("ALE/Asterix-v5")
    n_actions = env.action_space.n
    replay_buffer = ReplayBuffer(100_000)

    online_net = build_q_network(n_actions)
    target_net = build_q_network(n_actions)
    target_net.set_weights(online_net.get_weights())

    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
    loss_fn = tf.keras.losses.MeanSquaredError()

    gamma = 0.99
    batch_size = 32
    min_replay = 10_000
    epsilon_start = 1.0
    epsilon_final = 0.05
    epsilon_decay = 1_000_000
    update_target_freq = 10_000
    max_frames = 500_000

    log_interval = 10000

    stacked_frames = deque(maxlen=4)
    epsilon = epsilon_start
    frame = 0
    episode_rewards = []

    # 日志用于画图
    score_log = []
    step_log = []

    obs, _ = env.reset()
    state, stacked_frames = stack_frames(stacked_frames, obs, True)

    pbar = trange(max_frames, desc="Training")

    episode_reward = 0
    while frame < max_frames:
        # epsilon贪婪
        epsilon = max(epsilon_final, epsilon_start - (epsilon_start - epsilon_final) * frame / epsilon_decay)
        if np.random.rand() < epsilon:
            #随机探索
            action = env.action_space.sample()
        else:
            state_input = np.expand_dims(state, axis=0)
            q_values = online_net(state_input)
            #利用Q网络选择动作
            action = int(tf.argmax(q_values[0]).numpy())

        next_obs, reward, terminated, truncated, info = env.step(action)
        next_state, stacked_frames = stack_frames(stacked_frames, next_obs, False)
        done = terminated or truncated

        replay_buffer.push(state, action, reward, next_state, done)

        state = next_state
        frame += 1
        episode_reward += reward

        if done:
            episode_rewards.append(episode_reward)
            obs, _ = env.reset()
            state, stacked_frames = stack_frames(stacked_frames, obs, True)
            episode_reward = 0

        # 记录曲线
        if frame % log_interval == 0 and episode_rewards:
            avg_score = np.mean(episode_rewards[-10:])
            score_log.append(avg_score)
            step_log.append(frame / 1_000_000)

        # 训练
        if len(replay_buffer) > min_replay:
            states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)
            states = states.astype(np.float32)
            next_states = next_states.astype(np.float32)
            actions = actions.astype(np.int32)
            rewards = rewards.astype(np.float32)
            dones = dones.astype(np.float32)

            # Double DQN核心
            next_q_online = online_net(next_states)
            next_actions = tf.argmax(next_q_online, axis=1)
            next_q_target = target_net(next_states)
            next_q = tf.reduce_sum(next_q_target * tf.one_hot(next_actions, n_actions), axis=1)
            targets = rewards + gamma * (1 - dones) * next_q

            with tf.GradientTape() as tape:
                q_pred = online_net(states)
                actions_onehot = tf.one_hot(actions, n_actions)
                q_pred = tf.reduce_sum(q_pred * actions_onehot, axis=1)
                loss = loss_fn(targets, q_pred)
            grads = tape.gradient(loss, online_net.trainable_variables)
            optimizer.apply_gradients(zip(grads, online_net.trainable_variables))

            if frame % update_target_freq == 0:
                target_net.set_weights(online_net.get_weights())

        if episode_rewards:
            avg_r = np.mean(episode_rewards[-10:])
        else:
            avg_r = 0
        pbar.set_postfix(epsilon=epsilon, buffer=len(replay_buffer), reward=avg_r)
        pbar.update(1)
    pbar.close()

    # --- 3. 保存模型和画曲线 ---
    online_net.save_weights("double_dqn_asterix_tf.weights.h5")
    online_net.save("double_dqn_asterix_tf_model.h5")
    # 画学习曲线
    plt.figure(figsize=(8, 4))
    plt.plot(step_log, score_log, marker='o')
    plt.xlabel("Training steps (in millions)")
    plt.ylabel("Game Score (Asterix)")
    plt.title("Double DQN on Asterix")
    plt.grid(True)
    plt.show()

    # 如需保存数据为csv
    # import pandas as pd
    # pd.DataFrame({"step_million": step_log, "avg_score": score_log}).to_csv("asterix_training_curve.csv", index=False)

if __name__ == "__main__":
    train_double_dqn()