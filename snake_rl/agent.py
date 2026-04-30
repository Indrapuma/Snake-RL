from __future__ import annotations

import random
from collections import deque
from pathlib import Path

import numpy as np
import torch

from snake_rl.game import Direction, Point, SnakeGameAI
from snake_rl.model import LinearQNet, QTrainer


class Agent:
    def __init__(
        self,
        gamma: float = 0.9,
        learning_rate: float = 0.001,
        max_memory: int = 100_000,
        batch_size: int = 1_000,
        checkpoint_path: str = "artifacts/best_model.pth",
    ) -> None:
        self.n_games = 0
        self.gamma = gamma
        self.batch_size = batch_size
        self.memory = deque(maxlen=max_memory)
        self.model = LinearQNet(11, 256, 3)
        self.trainer = QTrainer(self.model, lr=learning_rate, gamma=self.gamma)
        self.checkpoint_path = Path(checkpoint_path)

    def get_state(self, game: SnakeGameAI) -> np.ndarray:
        head = game.snake[0]
        block = game.config.cell_size
        point_left = Point(head.x - block, head.y)
        point_right = Point(head.x + block, head.y)
        point_up = Point(head.x, head.y - block)
        point_down = Point(head.x, head.y + block)

        dir_left = game.direction == Direction.LEFT
        dir_right = game.direction == Direction.RIGHT
        dir_up = game.direction == Direction.UP
        dir_down = game.direction == Direction.DOWN

        state = [
            (dir_right and game.is_collision(point_right))
            or (dir_left and game.is_collision(point_left))
            or (dir_up and game.is_collision(point_up))
            or (dir_down and game.is_collision(point_down)),
            (dir_up and game.is_collision(point_right))
            or (dir_down and game.is_collision(point_left))
            or (dir_left and game.is_collision(point_up))
            or (dir_right and game.is_collision(point_down)),
            (dir_down and game.is_collision(point_right))
            or (dir_up and game.is_collision(point_left))
            or (dir_right and game.is_collision(point_up))
            or (dir_left and game.is_collision(point_down)),
            dir_left,
            dir_right,
            dir_up,
            dir_down,
            game.food.x < game.head.x,
            game.food.x > game.head.x,
            game.food.y < game.head.y,
            game.food.y > game.head.y,
        ]
        return np.array(state, dtype=int)

    def remember(self, state, action, reward, next_state, done) -> None:
        self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self) -> float:
        if len(self.memory) > self.batch_size:
            mini_sample = random.sample(self.memory, self.batch_size)
        else:
            mini_sample = list(self.memory)

        if not mini_sample:
            return 0.0

        states, actions, rewards, next_states, dones = zip(*mini_sample)
        return self.trainer.train_step(states, actions, rewards, next_states, dones)

    def train_short_memory(self, state, action, reward, next_state, done) -> float:
        return self.trainer.train_step(state, action, reward, next_state, done)

    def get_action(self, state: np.ndarray, explore: bool = True) -> list[int]:
        epsilon = max(5, 80 - self.n_games) if explore else 0
        final_move = [0, 0, 0]

        if explore and random.randint(0, 200) < epsilon:
            move = random.randint(0, 2)
        else:
            state_tensor = torch.tensor(state, dtype=torch.float)
            with torch.no_grad():
                prediction = self.model(state_tensor)
            move = int(torch.argmax(prediction).item())

        final_move[move] = 1
        return final_move

    def save(self, checkpoint_path: str | Path | None = None) -> None:
        path = Path(checkpoint_path) if checkpoint_path else self.checkpoint_path
        self.model.save(path)

    def load(self, checkpoint_path: str | None = None) -> None:
        path = Path(checkpoint_path) if checkpoint_path else self.checkpoint_path
        self.model.load(path)
