import gymnasium as gym
import torch
import time
from sac_agent import SACAgent

def evaluate_visual(env_name='Humanoid-v4', model_path='sac_Humanoid-v4.pth', episodes=5):
    env = gym.make(env_name, render_mode='human')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    action_range = float(env.action_space.high[0])
    agent = SACAgent(state_dim, action_dim, action_range, device)
    agent.load(model_path)
    print(f"Loaded model from {model_path}")

    for ep in range(episodes):
        state, _ = env.reset()
        done = False
        ep_ret = 0
        while not done:
            action = agent.select_action(state, eval=True)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            state = next_state
            ep_ret += reward
            time.sleep(0.03)  # 每步30ms，越大越慢
        print(f"Eval Episode {ep+1}, Return: {ep_ret:.1f}")
    env.close()

if __name__ == "__main__":
    evaluate_visual()