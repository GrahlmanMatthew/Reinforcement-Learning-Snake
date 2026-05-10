from __future__ import annotations

import torch

from snake_rl.agent.q_network import QNetwork


def test_output_shape() -> None:
    net = QNetwork()
    x = torch.zeros(4, 11)
    out = net(x)
    assert out.shape == (4, 3)


def test_deterministic_in_eval_mode() -> None:
    net = QNetwork()
    net.eval()
    x = torch.rand(1, 11)
    with torch.no_grad():
        out1 = net(x)
        out2 = net(x)
    assert torch.allclose(out1, out2)


def test_output_has_three_actions() -> None:
    net = QNetwork()
    x = torch.zeros(1, 11)
    out = net(x)
    assert out.shape[-1] == 3
