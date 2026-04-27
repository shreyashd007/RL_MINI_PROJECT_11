"""
Deep Q-Network version for the Indian junction environment.

Network input  : 4 normalised PCU loads + 1 emergency flag (5 dims)
Network output : Q-value per phase (4 dims)

Install: pip install torch numpy matplotlib
Run    : python traffic_dqn.py
"""
import random
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

from traffic_qlearning import IndianTrafficEnv


class QNet(nn.Module):
    def __init__(self, in_dim=5, out_dim=4, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x): return self.net(x)


class DQNAgent:
    def __init__(self, state_dim=5, n_actions=4,
                 lr=1e-3, gamma=0.95,
                 eps=1.0, eps_min=0.05, eps_decay=0.995,
                 buffer_size=10_000, batch_size=64, target_sync=25):
        self.online = QNet(state_dim, n_actions)
        self.target = QNet(state_dim, n_actions)
        self.target.load_state_dict(self.online.state_dict())
        self.opt = optim.Adam(self.online.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()
        self.gamma = gamma
        self.eps, self.eps_min, self.eps_decay = eps, eps_min, eps_decay
        self.n_actions = n_actions
        self.buffer = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self.target_sync = target_sync
        self.step_count = 0

    def _t(self, x): return torch.as_tensor(x, dtype=torch.float32)

    def act(self, s, greedy=False):
        if (not greedy) and random.random() < self.eps:
            return random.randint(0, self.n_actions - 1)
        with torch.no_grad():
            q = self.online(self._t(s))
        return int(torch.argmax(q).item())

    def remember(self, *tr): self.buffer.append(tr)

    def train_step(self):
        if len(self.buffer) < self.batch_size: return
        batch = random.sample(self.buffer, self.batch_size)
        s, a, r, s2, d = zip(*batch)
        s   = self._t(np.array(s)); s2 = self._t(np.array(s2))
        a   = torch.as_tensor(a, dtype=torch.long).unsqueeze(1)
        r   = self._t(r); d = self._t(d)
        q_pred = self.online(s).gather(1, a).squeeze(1)
        with torch.no_grad():
            q_next = self.target(s2).max(1).values
            q_target = r + self.gamma * q_next * (1 - d)
        loss = self.loss_fn(q_pred, q_target)
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        self.step_count += 1
        if self.step_count % self.target_sync == 0:
            self.target.load_state_dict(self.online.state_dict())

    def decay(self):
        self.eps = max(self.eps_min, self.eps * self.eps_decay)


def encode(env):
    return np.array(
        [q / (env.MAX_QUEUE * 3.0) for q in env.queue_pcu] +
        [1.0 if any(env.emergency) else 0.0],
        dtype=np.float32)


def train(episodes=300, seed=0):
    env = IndianTrafficEnv(seed=seed)
    agent = DQNAgent()
    rewards = []
    for ep in range(episodes):
        env.reset(); s = encode(env); total = 0; done = False
        while not done:
            a = agent.act(s)
            _, r, done, _ = env.step(a)
            s2 = encode(env)
            agent.remember(s, a, r, s2, float(done))
            agent.train_step()
            s = s2; total += r
        agent.decay()
        rewards.append(total)
        if (ep + 1) % 25 == 0:
            print(f"Episode {ep+1:3d} | reward={total:9.1f} | eps={agent.eps:.3f}")
    return agent, rewards


if __name__ == "__main__":
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    agent, rewards = train(episodes=300)

    plt.figure(figsize=(8, 4))
    plt.plot(rewards, color="#7c3aed")
    plt.title("DQN Training Reward (Indian Junction)")
    plt.xlabel("Episode"); plt.ylabel("Reward")
    plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig("dqn_results.png", dpi=130)
    print("Saved: dqn_results.png")
