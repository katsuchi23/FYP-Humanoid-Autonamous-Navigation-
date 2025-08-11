import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class Actor(nn.Module):
    def __init__(self, state_dim=79, action_dim=12, lr=3e-4, gamma=0.99):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 1024)
        self.fc2 = nn.Linear(1024, 1024)
        self.mu_head = nn.Linear(1024, action_dim)
        self.log_std_head = nn.Linear(1024, action_dim)
        
        self.lower_bounds = torch.tensor([-23.] * 12)
        self.upper_bounds = torch.tensor([23.] * 12)
        for i in [2, 5, 8, 11]:
            self.lower_bounds[i] = -45.
            self.upper_bounds[i] = 45.

        self.gamma = gamma
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)

    def forward(self, state):
        # Normalize the input state first
        # print(state)
        state_mean = state.mean(dim=0, keepdim=True)
        # print(state_mean)
        state_std = state.std(dim=0, keepdim=True, unbiased=False) # since the dimention is (1,79) N = 1 in std hence Nan
        # print(state_std)
        state = (state - state_mean) / (state_std + 1e-8)
        # print("Input state after normalization:", state)
        x = self.fc1(state)
        # print("After fc1:", x)
        x = F.relu(x)
        # print("After ReLU1:", x)

        x = self.fc2(x)
        # print("After fc2:", x)
        x = F.relu(x)
        # print("After ReLU2:", x)

        mu = self.mu_head(x)
        # print("Mu before clamp:", mu)
        # print("Mu NaN?", torch.isnan(mu).any())

        log_std = self.log_std_head(x)
        # print("Log_std before clamp:", log_std)
        log_std = torch.clamp(log_std, -20, 2)
        # print("Log_std after clamp:", log_std)
        std = torch.exp(log_std)
        # print("Std:", std)
        # print("Std NaN?", torch.isnan(std).any())
        return mu, std


    def sample(self, state):
        mu, std = self.forward(state)
        dist = torch.distributions.Normal(mu, std)
        z = dist.rsample()
        action_clipped = self.convert(z, device=state.device)
        log_prob = dist.log_prob(z).sum(axis=-1, keepdim=True)
        return action_clipped, log_prob

    def convert(self, action_raw, device=None):
        if isinstance(action_raw, torch.Tensor):
            action_raw = action_raw.detach().cpu().numpy()
        clipped_action = np.empty_like(action_raw)
        for i in range(12):
            lower = self.lower_bounds[i].item()
            upper = self.upper_bounds[i].item()
            clipped_action[..., i] = np.clip(action_raw[..., i], lower, upper)
        tensor_action = torch.tensor(clipped_action, dtype=torch.float32)
        if device is not None:
            tensor_action = tensor_action.to(device)
        return tensor_action

    def train_mc(self, states, actions, returns, critic):
        # states, actions, returns are torch tensors; returns is discounted sum of rewards
        values = critic(states).detach()
        advantages = returns - values

        mu, std = self.forward(states)
        actions = actions.to(mu.device)
        dist = torch.distributions.Normal(mu, std)
        log_probs = dist.log_prob(actions).sum(axis=-1, keepdim=True)
        actor_loss = -(log_probs * advantages).mean()

        self.optimizer.zero_grad()
        actor_loss.backward()
        self.optimizer.step()
        return actor_loss.item()

    def train_td(self, state, action, advantage):
        mu, std = self.forward(state)
        action = action.to(mu.device)
        dist = torch.distributions.Normal(mu, std)
        log_prob = dist.log_prob(action).sum(axis=-1, keepdim=True)
        actor_loss = -(log_prob * advantage).mean()

        self.optimizer.zero_grad()
        actor_loss.backward()
        self.optimizer.step()
        return actor_loss.item()
