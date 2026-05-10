# 🐍 Reinforcement Learning Snake

A Deep Q-Network agent that learns to play Snake from scratch, with a live Pygame visualizer showing the training process in real time.

![CI](https://github.com/GrahlmanMatthew/Reinforcement-Learning-Snake/actions/workflows/ci.yml/badge.svg)
![GitHub release](https://img.shields.io/github/v/release/GrahlmanMatthew/Reinforcement-Learning-Snake)

## Demo

| Episode 1 | Episode 100 | Episode 1000 |
|:---:|:---:|:---:|
| ![Episode 1](output/demo-ep-0001.gif) | ![Episode 100](output/demo-ep-0100.gif) | ![Episode 1000](output/demo-ep-1000.gif) |
| Fully random — no learning yet | Actively targeting food | Competent, purposeful play |

## How it works

The agent learns entirely from trial and error using a **Deep Q-Network (DQN)**.

**State representation** — each game tick the agent observes 11 values, each either 0 or 1:

| Index | Feature | Meaning |
|---|---|---|
| 0 | Danger straight | Moving forward next tick would cause a collision |
| 1 | Danger right | Turning right next tick would cause a collision |
| 2 | Danger left | Turning left next tick would cause a collision |
| 3 | Moving left | Current heading is left |
| 4 | Moving right | Current heading is right |
| 5 | Moving up | Current heading is up |
| 6 | Moving down | Current heading is down |
| 7 | Food left | Food is to the left of the head |
| 8 | Food right | Food is to the right of the head |
| 9 | Food up | Food is above the head |
| 10 | Food down | Food is below the head |

**Action space** — three relative actions: go straight, turn right, turn left. Absolute directions are deliberately excluded: turning 180° causes instant death and would dominate early exploration.

**Reward** — `+10` for eating food, `-10` for dying, `0` otherwise. A per-episode step limit (`100 + len(snake) × 20`) prevents the agent from looping indefinitely.

**DQN algorithm — step by step:**

1. The agent observes the current 11-feature state `s`.
2. With probability ε it picks a random action; otherwise it picks the action with the highest Q-value from the **online network**. This is epsilon-greedy exploration — ε starts at 1.0 (fully random) and decays by ×0.995 each episode down to a floor of 0.01.
3. The chosen action is executed in the game, producing a reward `r`, a new state `s'`, and a done flag.
4. The experience `(s, action, r, s', done)` is pushed into a **replay buffer** — a ring buffer capped at 100 000 entries. Old experiences are evicted once it fills.
5. A random mini-batch of 128 experiences is sampled from the buffer. Sampling randomly breaks the temporal correlation between consecutive game frames, which would otherwise cause the network to overfit to recent play.
6. For each experience, a target Q-value is computed:
   - Episode ended (death): `target = r`
   - Episode ongoing: `target = r + 0.9 × max Q_target(s')` — the 0.9 is the discount factor γ, which down-weights future rewards.
7. The mean squared error between the online network's Q-value predictions and the targets is backpropagated via Adam.
8. Every 100 steps the **target network** has its weights hard-copied from the online network. Using a separate, slowly-updated network to compute the targets in step 6 prevents the training signal from chasing a moving target, which would destabilise learning.

The result: a network with roughly 200 000 parameters that starts by flailing randomly and converges to a snake that consistently scores 20–50 within 1 000 episodes on CPU.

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
# Watch the latest checkpoint
python -m snake_rl.main watch

# Watch a specific episode checkpoint (saved at episode 1, then every 50 episodes)
python -m snake_rl.main watch --checkpoint output/checkpoint_ep0001.pt
python -m snake_rl.main watch --checkpoint output/checkpoint_ep0050.pt
python -m snake_rl.main watch --checkpoint output/checkpoint_ep0100.pt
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
