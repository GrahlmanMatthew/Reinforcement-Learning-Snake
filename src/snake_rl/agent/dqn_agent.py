from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from snake_rl.agent.q_network import QNetwork
from snake_rl.agent.replay_memory import Experience, ReplayMemory
from snake_rl.config.settings import (
    BATCH_SIZE,
    EPSILON_DECAY,
    EPSILON_MIN,
    EPSILON_START,
    GAMMA,
    LR,
    MEMORY_CAPACITY,
    TARGET_UPDATE_FREQ,
)


class DQNAgent:
    def __init__(self) -> None:
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._online = QNetwork().to(self._device)
        self._target = QNetwork().to(self._device)
        self._target.load_state_dict(self._online.state_dict())
        self._target.eval()

        self._optimizer = torch.optim.Adam(self._online.parameters(), lr=LR)
        self._memory = ReplayMemory(MEMORY_CAPACITY)
        self.epsilon: float = EPSILON_START
        self._steps_done: int = 0

    def select_action(self, state: np.ndarray) -> int:
        if random.random() < self.epsilon:
            return random.randint(0, 2)
        with torch.no_grad():
            t = torch.tensor(state, dtype=torch.float32, device=self._device).unsqueeze(0)
            return int(self._online(t).argmax(dim=1).item())

    def store_experience(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self._memory.push(Experience(state, action, reward, next_state, done))

    def train_step(self) -> float | None:
        if len(self._memory) < BATCH_SIZE:
            return None

        batch = self._memory.sample(BATCH_SIZE)
        dev = self._device
        states = torch.tensor(np.array([e.state for e in batch]), dtype=torch.float32, device=dev)
        actions = torch.tensor([e.action for e in batch], dtype=torch.long, device=dev)
        rewards = torch.tensor([e.reward for e in batch], dtype=torch.float32, device=dev)
        next_states = torch.tensor(
            np.array([e.next_state for e in batch]), dtype=torch.float32, device=dev
        )
        dones = torch.tensor([e.done for e in batch], dtype=torch.float32, device=dev)

        predicted_q = self._online(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            max_next_q = self._target(next_states).max(dim=1).values
            target_q = rewards + GAMMA * max_next_q * (1.0 - dones)

        loss = F.mse_loss(predicted_q, target_q)
        self._optimizer.zero_grad()
        loss.backward()
        self._optimizer.step()

        self._steps_done += 1
        if self._steps_done % TARGET_UPDATE_FREQ == 0:
            self.update_target_network()

        return loss.item()

    def update_target_network(self) -> None:
        self._target.load_state_dict(self._online.state_dict())

    def decay_epsilon(self) -> None:
        self.epsilon = max(EPSILON_MIN, self.epsilon * EPSILON_DECAY)

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "online_state_dict": self._online.state_dict(),
                "optimizer_state_dict": self._optimizer.state_dict(),
                "epsilon": self.epsilon,
                "steps_done": self._steps_done,
            },
            path,
        )

    def load_checkpoint(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location=self._device)
        self._online.load_state_dict(checkpoint["online_state_dict"])
        self._target.load_state_dict(checkpoint["online_state_dict"])
        self._optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.epsilon = checkpoint["epsilon"]
        self._steps_done = checkpoint["steps_done"]
