# Reinforcement Learning Snake

A Deep Q-Network agent that learns to play Snake from scratch, with a live Pygame visualizer showing the training process in real time.

![CI](https://github.com/GrahlmanMatthew/Reinforcement-Learning-Snake/actions/workflows/ci.yml/badge.svg)
![GitHub release](https://img.shields.io/github/v/release/GrahlmanMatthew/Reinforcement-Learning-Snake)

## Demo

> **TODO:** Record a GIF of the trained agent and add it here before the final PR.

## How it works

The agent learns entirely from trial and error using a **Deep Q-Network (DQN)** — no handcrafted heuristics, no human demonstrations.

**State representation** — each game tick, the agent observes an 11-element binary vector:

| Features | Description |
|---|---|
| Danger straight / right / left | Will the next step in each direction cause a collision? |
| Direction (one-hot) | Which way is the snake currently heading? |
| Food left / right / up / down | Where is the food relative to the head? |

**Action space** — three relative actions: go straight, turn right, turn left. Absolute directions are deliberately excluded: turning 180° causes instant death and would dominate early exploration.

**Reward** — `+10` for eating food, `-10` for dying, `0` otherwise. A per-episode step limit (`100 + len(snake) × 20`) prevents the agent from looping indefinitely.

**DQN algorithm** — the agent maintains two networks: an *online* network updated every step, and a *target* network refreshed every 100 steps. This separation stabilises training by preventing the Q-value targets from shifting while the online network is learning. Experiences are stored in a 100 000-entry replay buffer and sampled randomly each step, breaking the temporal correlations that destabilise gradient descent.

**Exploration** — epsilon-greedy decay from 1.0 → 0.01. Early training is almost entirely random; by episode ~500 the agent acts almost greedily.

The result: a network with roughly 200 000 parameters that starts by flailing randomly and converges to a snake that consistently scores 20–50 within 1000 episodes on CPU.

## Prerequisites

- Python 3.12
- [`uv`](https://github.com/astral-sh/uv) — install once via PowerShell: `powershell -c "irm https://astral.sh/uv/install.ps1 | iex"`

## Installation and setup

```bash
git clone https://github.com/GrahlmanMatthew/Reinforcement-Learning-Snake.git
cd Reinforcement-Learning-Snake
uv venv
uv pip install -e ".[dev]"
```

Then install the pre-commit hooks (Git Bash):

```bash
pip install pre-commit
pre-commit install
pre-commit install --hook-type commit-msg
```

## Usage

**Train with live visualizer:**

```bash
python -m snake_rl.main train
```

**Train headless (faster — no Pygame window):**

```bash
python -m snake_rl.main train --no-render --episodes 2000
```

**Watch a trained agent:**

```bash
python -m snake_rl.main watch
# or specify a checkpoint:
python -m snake_rl.main watch --checkpoint output/checkpoint.pt
```

Press `Escape` or close the window to stop.

## Configuration

All hyperparameters live in [`src/snake_rl/config/settings.py`](src/snake_rl/config/settings.py) and can be overridden via environment variables:

| Variable | Default | Description |
|---|---|---|
| `LR` | `0.001` | Adam learning rate |
| `GAMMA` | `0.9` | Discount factor |
| `DEBUG` | unset | Set to any value to enable debug logging |

## Running the tests

```bash
pytest tests/ -v
```

Lint and format check:

```bash
ruff check src/ tests/
ruff format --check src/ tests/
```
