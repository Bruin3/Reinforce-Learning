import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.atari_wrappers import AtariWrapper
import matplotlib.pyplot as plt
import os
import ale_py

# 训练参数
TOTAL_TIMESTEPS = 10_000_000   # 1千万帧，示例可先用较小值如1e6测试
SAVE_PATH = "./ppo_asterix"
RECORD_FILE = "training_records.npz"

# 环境超参数
env_id = "AsterixNoFrameskip-v4"
n_envs = 8  # Number of actors (进程数)
horizon = 128  # 每个采样周期步数

# 超参数与论文对齐
ppo_params = dict(
    n_steps=horizon,            # Horizon (T)
    batch_size=32 * 8,          # Minibatch size
    n_epochs=3,                 # Num. epochs
    gamma=0.99,                 # Discount (γ)
    gae_lambda=0.95,            # GAE parameter (λ)
    learning_rate=2.5e-4,       # Adam stepsize
    clip_range=0.1,             # Clipping parameter ε
    ent_coef=0.01,              # Entropy coeff. c2
    vf_coef=1.0,                # VF coeff. c1
    policy="CnnPolicy",         # 用CnnPolicy处理图像
    verbose=1
)

# 使用Atari环境推荐的预处理（帧堆叠/灰度等）
def make_env():
    def thunk():
        env = gym.make("ALE/Asterix-v5", frameskip=4, repeat_action_probability=0.0)
        env = AtariWrapper(env)
        return env
    return thunk

# 创建并行环境
env = DummyVecEnv([make_env() for _ in range(n_envs)])

# 检查是否有已保存模型
model_file = os.path.join(SAVE_PATH, "ppo_asterix.zip")
if os.path.exists(model_file):
    print("Loading existing model ...")
    model = PPO.load(model_file, env=env, device="auto")
    # 继续训练时，模型会自动加载参数
else:
    model = PPO(env=env, **ppo_params, tensorboard_log=SAVE_PATH)

# 记录训练结果
frame_counts = []
mean_rewards = []

# 加载历史记录（如有）
if os.path.exists(RECORD_FILE):
    data = np.load(RECORD_FILE)
    frame_counts = list(data['frames'])
    mean_rewards = list(data['rewards'])

# 训练与记录
TIMESTEPS_PER_BATCH = 100_000  # 每次保存/评估间隔
frames_so_far = frame_counts[-1] if frame_counts else 0

while frames_so_far < TOTAL_TIMESTEPS:
    # 训练
    model.learn(total_timesteps=TIMESTEPS_PER_BATCH, reset_num_timesteps=False, progress_bar=True)
    frames_so_far += TIMESTEPS_PER_BATCH

    # 评估：取最近一段的平均得分
    episode_rewards = []
    obs = env.reset()
    done = [False] * n_envs
    rewards = [0.0] * n_envs
    for _ in range(10):  # 评估10局
        obs = env.reset()
        for _ in range(5000):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            for i in range(n_envs):
                rewards[i] += reward[i]
                if done[i]:
                    episode_rewards.append(rewards[i])
                    rewards[i] = 0.0
    mean_reward = np.mean(episode_rewards)
    frame_counts.append(frames_so_far)
    mean_rewards.append(mean_reward)
    print(f"Frames: {frames_so_far}, Mean Score: {mean_reward}")

    # 保存模型和训练曲线
    os.makedirs(SAVE_PATH, exist_ok=True)
    model.save(model_file)
    np.savez(RECORD_FILE, frames=np.array(frame_counts), rewards=np.array(mean_rewards))

    # 绘制曲线
    plt.figure(figsize=(8, 5))
    plt.plot(frame_counts, mean_rewards, marker='o')
    plt.xlabel("Frames")
    plt.ylabel("Mean Score")
    plt.title("PPO on Asterix (Atari)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_PATH, "training_curve.png"))
    plt.close()

print("Training finished!")