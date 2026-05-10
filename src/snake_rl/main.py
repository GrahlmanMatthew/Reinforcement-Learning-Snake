from __future__ import annotations

import argparse
import csv
import logging
import os
from collections import deque
from pathlib import Path

from snake_rl.agent.dqn_agent import DQNAgent
from snake_rl.config.settings import (
    CHECKPOINT_FREQ,
    DEFAULT_EPISODES,
    RENDER_FPS,
    WATCH_FPS,
)
from snake_rl.game.snake_game import SnakeGame
from snake_rl.visualization.stats_panel import TrainingStats

logging.basicConfig(
    level=logging.DEBUG if os.environ.get("DEBUG") else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)

_OUTPUT = Path("output")
_CHECKPOINT = _OUTPUT / "checkpoint.pt"
_LOG_CSV = _OUTPUT / "training_log.csv"


def train(episodes: int = DEFAULT_EPISODES, render: bool = True) -> None:
    logger.info("Starting training: episodes=%d render=%s", episodes, render)

    renderer = None
    if render:
        from snake_rl.visualization.renderer import GameRenderer

        renderer = GameRenderer()

    game = SnakeGame()
    agent = DQNAgent()
    stats = TrainingStats()
    score_window: deque[float] = deque(maxlen=100)
    loss_window: deque[float] = deque(maxlen=50)

    _OUTPUT.mkdir(exist_ok=True)
    with open(_LOG_CSV, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["episode", "score", "avg_score_100", "epsilon", "steps", "loss"])

        for episode in range(1, episodes + 1):
            game.reset()
            episode_loss: list[float] = []

            while True:
                if render and renderer is not None:
                    if renderer.should_quit():
                        logger.info("Quit requested — stopping training at episode %d", episode)
                        renderer.close()
                        return
                    stats.episode = episode
                    stats.score = game.state.score
                    stats.epsilon = agent.epsilon
                    renderer.render_game(game.state)
                    renderer.render_stats(stats)
                    renderer.update_display()
                    renderer.tick(RENDER_FPS)

                state_vec = game.build_state_vector()
                action = agent.select_action(state_vec)
                _, reward, done = game.step(action)
                next_state_vec = game.build_state_vector()

                agent.store_experience(state_vec, action, reward, next_state_vec, done)
                loss = agent.train_step()
                if loss is not None:
                    episode_loss.append(loss)

                if done:
                    break

            score = game.state.score
            score_window.append(float(score))
            avg_score = sum(score_window) / len(score_window)
            mean_loss = sum(episode_loss) / len(episode_loss) if episode_loss else 0.0

            if score > stats.record:
                stats.record = score

            stats.avg_score = avg_score
            stats.score_history.append(avg_score)
            stats.loss_history.append(mean_loss)
            loss_window.append(mean_loss)

            agent.decay_epsilon()

            writer.writerow(
                [
                    episode,
                    score,
                    f"{avg_score:.3f}",
                    f"{agent.epsilon:.4f}",
                    game.state.steps,
                    f"{mean_loss:.6f}",
                ]
            )
            csv_file.flush()

            if episode % 100 == 0:
                logger.info(
                    "Episode %d | Score %d | Avg %.2f | Epsilon %.4f",
                    episode,
                    score,
                    avg_score,
                    agent.epsilon,
                )

            if episode == 1 or episode % CHECKPOINT_FREQ == 0:
                episode_ckpt = _OUTPUT / f"checkpoint_ep{episode:04d}.pt"
                agent.save_checkpoint(episode_ckpt)
                agent.save_checkpoint(_CHECKPOINT)

    agent.save_checkpoint(_CHECKPOINT)
    logger.info("Training complete. Checkpoint saved to %s", _CHECKPOINT)
    if renderer is not None:
        renderer.close()


def watch(checkpoint_path: Path = _CHECKPOINT) -> None:
    from snake_rl.visualization.renderer import GameRenderer

    logger.info("Loading checkpoint from %s", checkpoint_path)
    game = SnakeGame()
    agent = DQNAgent()
    agent.load_checkpoint(checkpoint_path)
    agent.epsilon = 0.0
    renderer = GameRenderer()
    stats = TrainingStats(epsilon=0.0)

    episode = 0
    while not renderer.should_quit():
        game.reset()
        episode += 1

        while True:
            if renderer.should_quit():
                break
            stats.episode = episode
            stats.score = game.state.score
            renderer.render_game(game.state)
            renderer.render_stats(stats)
            renderer.update_display()
            renderer.tick(WATCH_FPS)

            state_vec = game.build_state_vector()
            action = agent.select_action(state_vec)
            _, _, done = game.step(action)
            if done:
                if game.state.score > stats.record:
                    stats.record = game.state.score
                break

    renderer.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RL Snake — DQN agent")
    sub = parser.add_subparsers(dest="mode", required=True)

    train_p = sub.add_parser("train", help="Train the DQN agent")
    train_p.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    train_p.add_argument("--no-render", action="store_true")

    watch_p = sub.add_parser("watch", help="Watch a trained agent")
    watch_p.add_argument("--checkpoint", type=Path, default=_CHECKPOINT)

    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.mode == "train":
        train(episodes=args.episodes, render=not args.no_render)
    elif args.mode == "watch":
        watch(checkpoint_path=args.checkpoint)
