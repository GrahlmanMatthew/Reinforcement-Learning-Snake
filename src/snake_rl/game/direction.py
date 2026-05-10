from __future__ import annotations

from enum import Enum


class Direction(Enum):
    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3

    def turn_right(self) -> Direction:
        return Direction((self.value + 1) % 4)

    def turn_left(self) -> Direction:
        return Direction((self.value - 1) % 4)

    def delta(self) -> tuple[int, int]:
        """Return (dcol, drow) for one step in this direction."""
        return _DELTAS[self]


_DELTAS: dict[Direction, tuple[int, int]] = {
    Direction.UP: (0, -1),
    Direction.RIGHT: (1, 0),
    Direction.DOWN: (0, 1),
    Direction.LEFT: (-1, 0),
}
