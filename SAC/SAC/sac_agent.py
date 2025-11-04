import torch
import torch.optim as optim
import numpy as np
from mlp import MLP
from policy import GaussianPolicy

class SACAgent:
    def __init__(self, state_dim, action_dim, action_range, device):
        self.device = device
        self.gamma = 0.99
        self.tau = 0.005
        self.alpha = 0.2
        self.target_entropy = -action_dim

        self.policy = GaussianPolicy(state_dim, action_dim).to(device)
        self.policy_optim = optim.Adam(self.policy.parameters(), lr=3e-4)

        self.q1 = MLP(state_dim + action_dim, 1).to(device)
        self.q2 = MLP(state_dim + action_dim, 1).to(device)
        self.q1_target = MLP(state_dim + action_dim, 1).to(device)
        self.q2_target = MLP(state_dim + action_dim, 1).to(device)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())
        self.q1_optim = optim.Adam(self.q1.parameters(), lr=3e-4)
        self.q2_optim = optim.Adam(self.q2.parameters(), lr=3e-4)

        self.log_alpha = torch.tensor(np.log(self.alpha), requires_grad=True, device=device)
        self.alpha_optim = optim.Adam([self.log_alpha], lr=3e-4)
        self.action_range = action_range

    def select_action(self, state, eval=False):
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        if eval:
            with torch.no_grad():
                action, _, mean = self.policy.sample(state)
                return mean.cpu().detach().numpy()[0] * self.action_range
        else:
            action, _, _ = self.policy.sample(state)
            return action.cpu().detach().numpy()[0] * self.action_range

    def update(self, buffer, batch_size):
        s, a, r, s_, d = buffer.sample(batch_size)
        s, a, r, s_, d = s.to(self.device), a.to(self.device), r.to(self.device), s_.to(self.device), d.to(self.device)

        with torch.no_grad():
            a_next, logp_next, _ = self.policy.sample(s_)
            sa_next = torch.cat([s_, a_next], 1)
            q1_next = self.q1_target(sa_next)
            q2_next = self.q2_target(sa_next)
            q_next = torch.min(q1_next, q2_next) - self.alpha * logp_next
            q_target = r + (1 - d) * self.gamma * q_next

        sa = torch.cat([s, a], 1)
        q1_loss = ((self.q1(sa) - q_target) ** 2).mean()
        q2_loss = ((self.q2(sa) - q_target) ** 2).mean()
        self.q1_optim.zero_grad()
        q1_loss.backward()
        self.q1_optim.step()
        self.q2_optim.zero_grad()
        q2_loss.backward()
        self.q2_optim.step()

        a_new, logp_new, _ = self.policy.sample(s)
        sa_new = torch.cat([s, a_new], 1)
        q1_pi = self.q1(sa_new)
        q2_pi = self.q2(sa_new)
        q_pi = torch.min(q1_pi, q2_pi)
        policy_loss = (self.alpha * logp_new - q_pi).mean()
        self.policy_optim.zero_grad()
        policy_loss.backward()
        self.policy_optim.step()

        alpha_loss = -(self.log_alpha * (logp_new + self.target_entropy).detach()).mean()
        self.alpha_optim.zero_grad()
        alpha_loss.backward()
        self.alpha_optim.step()
        self.alpha = self.log_alpha.exp().item()

        for param, target_param in zip(self.q1.parameters(), self.q1_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        for param, target_param in zip(self.q2.parameters(), self.q2_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    def save(self, path):
        torch.save({
            'policy': self.policy.state_dict(),
            'q1': self.q1.state_dict(),
            'q2': self.q2.state_dict(),
            'q1_target': self.q1_target.state_dict(),
            'q2_target': self.q2_target.state_dict(),
            'policy_optim': self.policy_optim.state_dict(),
            'q1_optim': self.q1_optim.state_dict(),
            'q2_optim': self.q2_optim.state_dict(),
            'alpha': self.alpha,
            'log_alpha': self.log_alpha,
            'alpha_optim': self.alpha_optim.state_dict()
        }, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint['policy'])
        self.q1.load_state_dict(checkpoint['q1'])
        self.q2.load_state_dict(checkpoint['q2'])
        self.q1_target.load_state_dict(checkpoint['q1_target'])
        self.q2_target.load_state_dict(checkpoint['q2_target'])
        self.policy_optim.load_state_dict(checkpoint['policy_optim'])
        self.q1_optim.load_state_dict(checkpoint['q1_optim'])
        self.q2_optim.load_state_dict(checkpoint['q2_optim'])
        self.alpha = checkpoint['alpha']
        self.log_alpha = checkpoint['log_alpha']
        self.alpha_optim.load_state_dict(checkpoint['alpha_optim'])