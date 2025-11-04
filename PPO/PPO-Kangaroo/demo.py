import gymnasium as gym
import numpy as np
import torch
import cv2
from stable_baselines3 import PPO
from stable_baselines3.common.atari_wrappers import AtariWrapper
import ale_py

# -------- 配置部分 --------
env_id = "KangarooNoFrameskip-v4"
MODEL_PATH = "./ppo_kangaroo/ppo_kangaroo.zip"

# -------- 创建单环境并做预处理 --------
def make_env():
    env = gym.make(env_id, render_mode="rgb_array", frameskip=4, repeat_action_probability=0.0)
    env = AtariWrapper(env)
    return env

env = make_env()

# -------- 加载训练好的模型 --------
model = PPO.load(MODEL_PATH, env=env, device="auto")

# -------- 展示1局游戏 --------
obs, _ = env.reset()
done = False
score = 0
step = 0

while not done:
    # 模型预测动作
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    score += reward

    # 获取当前帧，显示
    frame = env.render()  # 会返回rgb_array
    cv2.imshow("Kangaroo (PPO Demo)", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    key = cv2.waitKey(200)  # 10ms一帧
    if key == ord('q'):
        break
    step += 1
    if step > 10000:  # 最多演示10000步，防止死循环
        break

print(f"演示结束，总得分: {score}")
env.close()
cv2.destroyAllWindows()