from __future__ import annotations
import random
from collections import deque
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

class QNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_sizes=(128, 128)):
        super().__init__()
        layers = []
        in_dim = state_dim
        for h in hidden_sizes:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, action_dim))
        self.net = nn.Sequential(*layers)
    def forward(self, x):
        return self.net(x)

@dataclass
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: float

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)
    def push(self, *args):
        self.buffer.append(Transition(*args))
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states = torch.tensor(np.array([b.state for b in batch]), dtype=torch.float32)
        actions = torch.tensor([b.action for b in batch], dtype=torch.int64).unsqueeze(1)
        rewards = torch.tensor([b.reward for b in batch], dtype=torch.float32).unsqueeze(1)
        next_states = torch.tensor(np.array([b.next_state for b in batch]), dtype=torch.float32)
        dones = torch.tensor([b.done for b in batch], dtype=torch.float32).unsqueeze(1)
        return states, actions, rewards, next_states, dones
    def __len__(self):
        return len(self.buffer)

class DQNAgent:
    def __init__(self, state_dim, action_dim, config, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        hidden_sizes = tuple(config["hidden_sizes"])
        self.q = QNetwork(state_dim, action_dim, hidden_sizes).to(self.device)
        self.q_target = QNetwork(state_dim, action_dim, hidden_sizes).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.optimizer = optim.Adam(self.q.parameters(), lr=config["lr"])
        self.gamma = config["gamma"]
        self.batch_size = config["batch_size"]
        self.target_update = config["target_update"]
        self.min_replay = config["min_replay"]
        self.action_dim = action_dim
        self.replay = ReplayBuffer(config["replay_size"])
        self.train_steps = 0

    def act(self, state, epsilon=0.0):
        if random.random() < epsilon:
            return random.randrange(self.action_dim)
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            return int(torch.argmax(self.q(s), dim=1).item())

    def update(self):
        if len(self.replay) < self.min_replay:
            return None
        states, actions, rewards, next_states, dones = self.replay.sample(self.batch_size)
        states = states.to(self.device); actions = actions.to(self.device); rewards = rewards.to(self.device)
        next_states = next_states.to(self.device); dones = dones.to(self.device)
        q_values = self.q(states).gather(1, actions)
        with torch.no_grad():
            next_q = self.q_target(next_states).max(dim=1, keepdim=True)[0]
            target = rewards + self.gamma * (1.0 - dones) * next_q
        loss = nn.functional.smooth_l1_loss(q_values, target)
        self.optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.q.parameters(), 10.0); self.optimizer.step()
        self.train_steps += 1
        if self.train_steps % self.target_update == 0:
            self.q_target.load_state_dict(self.q.state_dict())
        return float(loss.item())

    def save(self, path):
        torch.save(self.q.state_dict(), path)
    def load(self, path):
        state = torch.load(path, map_location=self.device)
        self.q.load_state_dict(state); self.q_target.load_state_dict(state)
