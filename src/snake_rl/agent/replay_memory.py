from __future__ import annotations

import random
from collections import deque
from typing import NamedTuple

import numpy as np


class Experience(NamedTuple):
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class ReplayMemory:
    def __init__(self, capacity: int) -> None:
        self._buffer: deque[Experience] = deque(maxlen=capacity)

    def push(self, experience: Experience) -> None:
        self._buffer.append(experience)

    def sample(self, batch_size: int) -> list[Experience]:
        if len(self._buffer) < batch_size:
            raise ValueError(
                f"Cannot sample {batch_size} experiences from buffer of size {len(self._buffer)}"
            )
        return random.sample(self._buffer, batch_size)

    def __len__(self) -> int:
        return len(self._buffer)
