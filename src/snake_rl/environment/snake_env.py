from __future__ import annotations

import gymnasium
import numpy as np
from gymnasium import spaces

from snake_rl.game.snake_game import SnakeGame


class SnakeEnv(gymnasium.Env):
    """Gymnasium wrapper around SnakeGame for compatibility with standard RL tooling."""

    metadata = {"render_modes": []}

    def __init__(self) -> None:
        super().__init__()
        self._game = SnakeGame()
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(11,), dtype=np.float32)
        self.action_space = spaces.Discrete(3)

    def reset(
        self, *, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self._game.reset()
        return self._game.build_state_vector(), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        _, reward, done = self._game.step(action)
        obs = self._game.build_state_vector()
        return obs, reward, done, False, {"score": self._game.state.score}

    def render(self) -> None:
        # Rendering is handled externally by GameRenderer — this env is headless
        pass
