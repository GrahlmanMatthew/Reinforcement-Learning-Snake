from __future__ import annotations

import numpy as np
import pytest

from snake_rl.agent.replay_memory import Experience, ReplayMemory


def _make_experience(value: float = 0.0) -> Experience:
    state = np.zeros(11, dtype=np.float32) + value
    return Experience(state=state, action=0, reward=0.0, next_state=state, done=False)


def test_push_and_len() -> None:
    mem = ReplayMemory(capacity=10)
    for i in range(5):
        mem.push(_make_experience(float(i)))
    assert len(mem) == 5


def test_capacity_limit() -> None:
    mem = ReplayMemory(capacity=5)
    for i in range(8):
        mem.push(_make_experience(float(i)))
    assert len(mem) == 5


def test_sample_returns_batch_size() -> None:
    mem = ReplayMemory(capacity=100)
    for i in range(20):
        mem.push(_make_experience(float(i)))
    batch = mem.sample(10)
    assert len(batch) == 10


def test_sample_requires_enough_data() -> None:
    mem = ReplayMemory(capacity=100)
    mem.push(_make_experience())
    with pytest.raises(ValueError):
        mem.sample(10)


def test_sample_contains_experience_objects() -> None:
    mem = ReplayMemory(capacity=50)
    for i in range(20):
        mem.push(_make_experience(float(i)))
    batch = mem.sample(5)
    assert all(isinstance(e, Experience) for e in batch)
