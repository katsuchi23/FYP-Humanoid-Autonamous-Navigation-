import torch
import torch.nn as nn
import torch.nn.functional as F

class Critic(nn.Module): # For action value
    def __init__(self, state_dim=79, lr=3e-4, gamma=0.99):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 1024)
        self.fc2 = nn.Linear(1024, 1024)
        self.v_head = nn.Linear(1024, 1)

        self.gamma = gamma
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        v = self.v_head(x)
        return v

    def train_mc(self, states, returns):
        values = self(states)
        critic_loss = F.mse_loss(values, returns)

        self.optimizer.zero_grad()
        critic_loss.backward()
        self.optimizer.step()
        return critic_loss.item()

    def train_td(self, state, reward, next_state, done):
        target = reward + self.gamma * self(next_state).detach() * (1 - done)
        value = self(state)

        critic_loss = F.mse_loss(value, target)

        self.optimizer.zero_grad()
        critic_loss.backward()
        self.optimizer.step()
        return critic_loss.item()
