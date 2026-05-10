from __future__ import annotations

from snake_rl.config.constants import GRID_COLS, GRID_ROWS
from snake_rl.game.direction import Direction
from snake_rl.game.snake_game import SnakeGame


def _make_game() -> SnakeGame:
    return SnakeGame()


def test_reset_places_snake_and_food() -> None:
    game = _make_game()
    state = game.reset()
    assert len(state.snake) > 0
    assert state.food not in state.snake
    col, row = state.food
    assert 0 <= col < GRID_COLS
    assert 0 <= row < GRID_ROWS


def test_eating_food_increases_score() -> None:
    game = _make_game()
    state = game.reset()

    # Manually place food directly in front of the snake head
    head = state.snake[0]
    dc, dr = state.direction.delta()
    food_pos = (head[0] + dc, head[1] + dr)

    # Only proceed if food position is valid (not a wall or body)
    if (
        0 <= food_pos[0] < GRID_COLS
        and 0 <= food_pos[1] < GRID_ROWS
        and food_pos not in state.snake
    ):
        game._state.food = food_pos  # type: ignore[attr-defined]
        _, reward, _ = game.step(0)  # action=straight
        assert game.state.score == 1
        assert reward == 10.0


def test_death_on_wall_collision() -> None:
    game = _make_game()
    state = game.reset()

    # Drive the snake into a wall by forcing it left until it exits
    game._state.direction = Direction.UP  # type: ignore[attr-defined]
    # Force the snake head to the top row
    game._state.snake = [(state.snake[0][0], 0)] + state.snake[1:]  # type: ignore[attr-defined]

    _, reward, done = game.step(0)  # straight = up = out of bounds
    assert done is True
    assert reward == -10.0


def test_death_on_self_collision() -> None:
    game = _make_game()
    game.reset()

    # Build a snake long enough to collide with itself by maneuvering
    # Simplest: manually construct a state where going straight hits the body
    # Snake: head at (5,5) going RIGHT, body occupies (6,5)
    game._state.snake = [(5, 5), (4, 5), (3, 5), (3, 6), (4, 6), (5, 6), (6, 6), (6, 5)]  # type: ignore[attr-defined]
    game._state.direction = Direction.RIGHT  # type: ignore[attr-defined]

    _, reward, done = game.step(0)  # straight into (6,5) which is body
    assert done is True
    assert reward == -10.0


def test_state_vector_shape() -> None:
    game = _make_game()
    game.reset()
    vec = game.build_state_vector()
    assert vec.shape == (11,)


def test_state_vector_values_are_binary() -> None:
    game = _make_game()
    game.reset()
    vec = game.build_state_vector()
    assert set(vec.tolist()).issubset({0.0, 1.0})


def test_step_limit_triggers_done() -> None:
    game = _make_game()
    game.reset()
    # Exhaust steps by looping straight until step limit hit
    done = False
    for _ in range(10_000):
        _, _, done = game.step(0)
        if done:
            break
    assert done is True
