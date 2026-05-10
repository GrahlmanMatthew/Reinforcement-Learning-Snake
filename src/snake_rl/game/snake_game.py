from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from snake_rl.config.constants import GRID_COLS, GRID_ROWS
from snake_rl.config.settings import STEP_LIMIT_BASE, STEP_LIMIT_PER_SEGMENT
from snake_rl.game.direction import Direction

# Actions: 0=straight, 1=turn right, 2=turn left
_ACTION_STRAIGHT = 0
_ACTION_RIGHT = 1
_ACTION_LEFT = 2


@dataclass
class GameState:
    snake: list[tuple[int, int]]  # (col, row), head at index 0
    food: tuple[int, int]
    direction: Direction
    score: int
    steps: int


class SnakeGame:
    def __init__(self) -> None:
        self._state: GameState = self._make_initial_state()

    @property
    def state(self) -> GameState:
        return self._state

    def reset(self) -> GameState:
        self._state = self._make_initial_state()
        return self._state

    def step(self, action: int) -> tuple[GameState, float, bool]:
        """Advance one game tick. Returns (new_state, reward, done)."""
        s = self._state
        direction = _apply_action(s.direction, action)
        dc, dr = direction.delta()
        head = (s.snake[0][0] + dc, s.snake[0][1] + dr)

        if self._is_collision(head, s.snake):
            self._state = GameState(
                snake=s.snake,
                food=s.food,
                direction=direction,
                score=s.score,
                steps=s.steps + 1,
            )
            return self._state, -10.0, True

        ate_food = head == s.food
        new_snake = [head] + s.snake if ate_food else [head] + s.snake[:-1]
        new_score = s.score + 1 if ate_food else s.score
        new_food = self._place_food(new_snake) if ate_food else s.food
        new_steps = s.steps + 1
        step_limit = STEP_LIMIT_BASE + len(new_snake) * STEP_LIMIT_PER_SEGMENT

        self._state = GameState(
            snake=new_snake,
            food=new_food,
            direction=direction,
            score=new_score,
            steps=new_steps,
        )

        if new_steps >= step_limit:
            return self._state, -10.0, True

        return self._state, 10.0 if ate_food else 0.0, False

    def build_state_vector(self) -> np.ndarray:
        """Return the 11-feature binary state vector for the current game state."""
        s = self._state
        head = s.snake[0]
        direction = s.direction

        right_dir = direction.turn_right()
        left_dir = direction.turn_left()

        def danger(d: Direction) -> float:
            dc, dr = d.delta()
            next_cell = (head[0] + dc, head[1] + dr)
            return 1.0 if self._is_collision(next_cell, s.snake) else 0.0

        food_left = 1.0 if s.food[0] < head[0] else 0.0
        food_right = 1.0 if s.food[0] > head[0] else 0.0
        food_up = 1.0 if s.food[1] < head[1] else 0.0
        food_down = 1.0 if s.food[1] > head[1] else 0.0

        return np.array(
            [
                danger(direction),
                danger(right_dir),
                danger(left_dir),
                1.0 if direction == Direction.LEFT else 0.0,
                1.0 if direction == Direction.RIGHT else 0.0,
                1.0 if direction == Direction.UP else 0.0,
                1.0 if direction == Direction.DOWN else 0.0,
                food_left,
                food_right,
                food_up,
                food_down,
            ],
            dtype=np.float32,
        )

    def _is_collision(self, point: tuple[int, int], snake: list[tuple[int, int]]) -> bool:
        col, row = point
        if col < 0 or col >= GRID_COLS or row < 0 or row >= GRID_ROWS:
            return True
        return point in snake[1:]  # head can occupy its own position briefly

    def _place_food(self, snake: list[tuple[int, int]]) -> tuple[int, int]:
        snake_set = set(snake)
        all_cells = {(c, r) for c in range(GRID_COLS) for r in range(GRID_ROWS)}
        free = list(all_cells - snake_set)
        if not free:
            return snake[0]  # board full — shouldn't happen in normal play
        return random.choice(free)

    def _make_initial_state(self) -> GameState:
        mid_col = GRID_COLS // 2
        mid_row = GRID_ROWS // 2
        snake = [(mid_col, mid_row), (mid_col - 1, mid_row), (mid_col - 2, mid_row)]
        food = self._place_food(snake)
        return GameState(snake=snake, food=food, direction=Direction.RIGHT, score=0, steps=0)


def _apply_action(direction: Direction, action: int) -> Direction:
    if action == _ACTION_RIGHT:
        return direction.turn_right()
    if action == _ACTION_LEFT:
        return direction.turn_left()
    return direction
