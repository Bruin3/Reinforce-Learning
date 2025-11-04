import gymnasium as gym
import numpy as np
import ale_py
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, Model
from collections import deque
import random
from tqdm.notebook import tqdm
from DuelingDQN import DuelingDQN
from PrioritizedReplayBuffer import PrioritizedReplayBuffer

###
import os
###

env = gym.make("ALE/Atlantis-v5", frameskip=1, render_mode=None)
env = gym.wrappers.AtariPreprocessing(
    env,
    noop_max=10, frame_skip=4, terminal_on_life_loss=False,
    screen_size=84, grayscale_obs=True, grayscale_newaxis=False
)
env = gym.wrappers.FrameStackObservation(env, stack_size=4)
env = gym.wrappers.RecordEpisodeStatistics(env, buffer_length=1000)
action_size = env.action_space.n

main_network = DuelingDQN(action_size)
target_network = DuelingDQN(action_size)
dummy_state = np.zeros((1, 84, 84, 4), dtype=np.uint8)
main_network(dummy_state)
target_network(dummy_state)


### target_network.set_weights(main_network.get_weights())
weights_path = 'dqn_atlantis_ep.weights.h5'  # 你的模型参数文件

if os.path.exists(weights_path):
    print(f'检测到模型参数文件 {weights_path}，正在加载权重...')
    main_network.load_weights(weights_path)
    target_network.load_weights(weights_path)
else:
    print('未检测到模型参数文件，使用新模型参数初始化。')
    target_network.set_weights(main_network.get_weights())
###

# 假设 n_step = 3, gamma = 0.99
n_step = 3
gamma = 0.99
nstep_buffer = []  # FIFO 队列，最多 n 步

def get_nstep_transition(nstep_buffer, gamma):
    R = 0
    for i, (_, _, reward, _, _) in enumerate(nstep_buffer):
        R += (gamma ** i) * reward
    state, action, _, _, _ = nstep_buffer[0]
    next_state, _, _, _, done = nstep_buffer[-1]
    return (state, action, R, next_state, done)

def train_step(
    main_network, target_network, buffer, optimizer, batch_size, action_size, gamma, beta=0.4
):
    # 1. 采样 batch
    batch, idxs, weights = buffer.sample(batch_size, beta)
    states = np.stack([b[0] for b in batch])
    actions = np.array([b[1] for b in batch])
    rewards = np.array([b[2] for b in batch], dtype=np.float32)
    next_states = np.stack([b[3] for b in batch])
    dones = np.array([b[4] for b in batch], dtype=np.float32)
    weights = np.array(weights, dtype=np.float32)

    # 2. 计算 target Q
    # q_next = target_network(next_states)
    # q_next_max = tf.reduce_max(q_next, axis=1).numpy()
    # td_target = rewards + (1.0 - dones) * gamma * q_next_max
    q_next_main = main_network(next_states, training=True)
    best_actions = tf.argmax(q_next_main, axis=1)
    q_next_target = target_network(next_states)
    q_next_target_np = q_next_target.numpy()
    q_next_double = q_next_target_np[np.arange(batch_size), best_actions.numpy()]
    td_target = rewards + (gamma ** n_step)*(1.0 - dones) * q_next_double

    # 3. 反向传播与更新
    with tf.GradientTape() as tape:
        q_eval = main_network(states, training=True)
        actions_onehot = tf.one_hot(actions, action_size)
        q_a = tf.reduce_sum(q_eval * actions_onehot, axis=1)
        loss = tf.reduce_mean(weights * tf.square(td_target - q_a))
    grads = tape.gradient(loss, main_network.trainable_variables)
    optimizer.apply_gradients(zip(grads, main_network.trainable_variables))

    # 4. 更新优先级
    td_errors = td_target - q_a.numpy()
    for i in range(batch_size):
        buffer.update(idxs[i], td_errors[i])

    return loss.numpy(), td_errors

buffer = PrioritizedReplayBuffer(100_000)
optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
batch_size = 32
gamma = 0.99
update_target_steps = 1000
epsilon = 0
epsilon_min = 0
epsilon_decay = 0
beta = 0.4

num_episodes = 1000
step = 0

for episode in tqdm(range(num_episodes)):
    ###
    if episode % 100 == 0 and episode > 0:
        main_network.save_weights(f'dqn_atlantis_ep.weights.h5')
        print(f'保存模型到 dqn_atlantis_ep.h5')
    ###
    state, _ = env.reset()
    state = np.transpose(state, (1, 2, 0))
    episode_reward = 0
    done = False
    while not done:
        ###
        ###
        state_input = np.expand_dims(state, axis=0)
        q_values = main_network(state_input, training=True).numpy()[0]
        action = np.argmax(q_values)
        next_state, reward, terminated, truncated, _ = env.step(action)
        next_state = np.transpose(next_state, (1, 2, 0))
        reward = np.clip(reward, -1, 1)
        done = terminated or truncated
        episode_reward += reward
        nstep_buffer.append((state, action, reward, next_state, done))
        if len(nstep_buffer) == n_step:
            nstep_transition = get_nstep_transition(nstep_buffer, gamma)
            buffer.push(nstep_transition, td_error=1.0)  # 初始优先级
            nstep_buffer.pop(0)
        state = next_state

        # 训练
        if buffer.n_entries >= batch_size:
            ###
            ###

            loss = train_step(main_network, target_network, buffer, optimizer, batch_size, action_size, gamma)

            # target网络同步
            if step % update_target_steps == 0:
                target_network.set_weights(main_network.get_weights())
            step += 1

    print(f"Episode {episode}: Reward={episode_reward:.1f}, Epsilon={epsilon:.3f}")