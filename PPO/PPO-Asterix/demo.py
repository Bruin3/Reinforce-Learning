import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.atari_wrappers import AtariWrapper
import time
import ale_py

# 路径设置
MODEL_PATH = "./ppo_asterix/ppo_asterix.zip"

# 构建环境
env = gym.make("AsterixNoFrameskip-v4", render_mode="human", frameskip=4, repeat_action_probability=0.0)
env = AtariWrapper(env)

# 加载模型
model = PPO.load(MODEL_PATH, env=env, device="auto")

n_episodes = 5  # 展示几局
for ep in range(n_episodes):
    obs, info = env.reset()
    done = False
    episode_reward = 0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        episode_reward += reward
        done = terminated or truncated
        # 控制可视化速度，太快可以加sleep
        time.sleep(0.01)
    print(f"Episode {ep+1} finished with score: {episode_reward}")

env.close()