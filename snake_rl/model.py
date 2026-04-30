from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn, optim


class LinearQNet(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int) -> None:
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.linear1(x))
        return self.linear2(x)

    def save(self, file_name: str | Path) -> None:
        path = Path(file_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    def load(self, file_name: str | Path, map_location: str | None = None) -> None:
        state_dict = torch.load(Path(file_name), map_location=map_location or "cpu")
        self.load_state_dict(state_dict)
        self.eval()


class QTrainer:
    def __init__(self, model: LinearQNet, lr: float, gamma: float) -> None:
        self.model = model
        self.gamma = gamma
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()

    def train_step(self, state, action, reward, next_state, done) -> float:
        state_tensor = torch.tensor(np.asarray(state), dtype=torch.float)
        next_state_tensor = torch.tensor(np.asarray(next_state), dtype=torch.float)
        action_tensor = torch.tensor(np.asarray(action), dtype=torch.long)
        reward_tensor = torch.tensor(np.asarray(reward), dtype=torch.float)

        if state_tensor.ndim == 1:
            state_tensor = state_tensor.unsqueeze(0)
            next_state_tensor = next_state_tensor.unsqueeze(0)
            action_tensor = action_tensor.unsqueeze(0)
            reward_tensor = reward_tensor.unsqueeze(0)
            done = (done,)

        prediction = self.model(state_tensor)
        target = prediction.detach().clone()

        with torch.no_grad():
            next_prediction = self.model(next_state_tensor)

        for index, finished in enumerate(done):
            q_new = reward_tensor[index]
            if not finished:
                q_new = reward_tensor[index] + self.gamma * torch.max(next_prediction[index])
            move_index = torch.argmax(action_tensor[index]).item()
            target[index][move_index] = q_new

        self.optimizer.zero_grad()
        loss = self.criterion(prediction, target)
        loss.backward()
        self.optimizer.step()
        return float(loss.item())
