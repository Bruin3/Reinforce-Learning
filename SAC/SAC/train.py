import os
import gymnasium as gym
import torch
from sac_agent import SACAgent
from replay_buffer import ReplayBuffer
import numpy as np


def train(env_name='Humanoid-v4', num_steps=2_000_000, save_interval=100_000, batch_size=256, start_steps=10_000, buffer_size=1_000_000, resume_path=None):
    env = gym.make(env_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    action_range = float(env.action_space.high[0])
    agent = SACAgent(state_dim, action_dim, action_range, device)
    buffer = ReplayBuffer(buffer_size)
    save_path = f"sac_{env_name}.pth"
    if resume_path is not None and os.path.exists(resume_path):
        agent.load(resume_path)
        print(f"Loaded checkpoint: {resume_path}")

    state, _ = env.reset()
    done, episode_reward, steps = False, 0, 0
    episode_rewards = []
    for step in range(1, num_steps + 1):
        if step < start_steps:
            action = env.action_space.sample()
        else:
            action = agent.select_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        buffer.push(state, action, reward, next_state, float(done))
        state = next_state
        episode_reward += reward
        steps += 1
        if done:
            state, _ = env.reset()
            episode_rewards.append(episode_reward)
            print(f"Step: {step}, Episode Return: {episode_reward:.1f}")
            episode_reward, steps = 0, 0
        if len(buffer) > batch_size:
            agent.update(buffer, batch_size)
        if step % save_interval == 0:
            agent.save(save_path)
            print(f"Saved model at step {step}.")
        state_batch = torch.FloatTensor(np.random.randn(32, state_dim)).to(device)
        with torch.no_grad():
            mean, std = agent.policy(state_batch)
            print('policy mean:', mean.mean().item(), 'policy std:', std.mean().item())
    env.close()

if __name__ == "__main__":
    train(env_name='Humanoid-v4', num_steps=2_000_000, resume_path='sac_Humanoid-v4.pth')