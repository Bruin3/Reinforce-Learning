import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.atari_wrappers import AtariWrapper
import matplotlib.pyplot as plt
import os
import ale_py

# -------- 参数区（可自定义） --------
env_id = "KangarooNoFrameskip-v4"
n_envs = 8
horizon = 128
SAVE_PATH = "./ppo_kangaroo"
RECORD_FILE = "training_records_kangaroo.npz"
model_file = os.path.join(SAVE_PATH, "ppo_kangaroo.zip")
TOTAL_TIMESTEPS = 10_000_000   # 推荐设置1千万帧（论文量级）
TIMESTEPS_PER_BATCH = 500_000  # 每10万帧保存一次

# PPO超参数
ppo_params = dict(
    n_steps=horizon,
    batch_size=32 * 8,
    n_epochs=3,
    gamma=0.99,
    gae_lambda=0.95,
    learning_rate=2.5e-4,
    clip_range=0.1,
    ent_coef=0.01,
    vf_coef=1.0,
    policy="CnnPolicy",
    verbose=1
)

# -------- 环境封装 --------
def make_env():
    def thunk():
        env = gym.make(env_id, frameskip=4, repeat_action_probability=0.0)
        env = AtariWrapper(env)
        return env
    return thunk

env = DummyVecEnv([make_env() for _ in range(n_envs)])

# -------- 模型加载/新建 --------
if os.path.exists(model_file):
    print("Loading existing model ...")
    model = PPO.load(model_file, env=env, device="auto")
else:
    os.makedirs(SAVE_PATH, exist_ok=True)
    model = PPO(env=env, **ppo_params, tensorboard_log=SAVE_PATH)

# -------- 训练记录加载/新建 --------
frame_counts = []
mean_rewards = []
if os.path.exists(RECORD_FILE):
    data = np.load(RECORD_FILE)
    frame_counts = list(data['frames'])
    mean_rewards = list(data['rewards'])
frames_so_far = frame_counts[-1] if frame_counts else 0

# -------- 主循环：训练+评估+保存 --------
while frames_so_far < TOTAL_TIMESTEPS:
    # 训练一批
    model.learn(total_timesteps=TIMESTEPS_PER_BATCH, reset_num_timesteps=False, progress_bar=True)
    frames_so_far += TIMESTEPS_PER_BATCH

    # -------- 评估 --------
    episode_rewards = []
    rewards = [0.0] * n_envs
    for _ in range(10):  # 评估10局
        obs = env.reset()
        dones = [False] * n_envs
        for _ in range(5000):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, dones, info = env.step(action)
            for i in range(n_envs):
                rewards[i] += reward[i]
                if dones[i]:
                    episode_rewards.append(rewards[i])
                    rewards[i] = 0.0
            # 如果全部done，可以break
            if all(dones):
                break
    mean_reward = np.mean(episode_rewards) if episode_rewards else 0
    frame_counts.append(frames_so_far)
    mean_rewards.append(mean_reward)
    print(f"Frames: {frames_so_far}, Mean Score: {mean_reward}")

    # -------- 保存模型和训练曲线 --------
    model.save(model_file)
    np.savez(RECORD_FILE, frames=np.array(frame_counts), rewards=np.array(mean_rewards))
    plt.figure(figsize=(8, 5))
    plt.plot(frame_counts, mean_rewards, marker='o')
    plt.xlabel("Frames")
    plt.ylabel("Mean Score")
    plt.title("PPO on Kangaroo (Atari)")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_PATH, "training_curve.png"))
    plt.close()

print("Training finished!")