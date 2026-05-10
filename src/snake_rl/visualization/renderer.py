from __future__ import annotations

import pygame

from snake_rl.config.constants import (
    CELL_PX,
    COLOUR_BG,
    COLOUR_FOOD,
    COLOUR_GRID,
    COLOUR_SNAKE_BODY,
    COLOUR_SNAKE_HEAD,
    GAME_H,
    GAME_TOP_PAD,
    GAME_W,
    GRID_COLS,
    GRID_ROWS,
    PANEL_W,
    WINDOW_H,
    WINDOW_W,
)
from snake_rl.game.snake_game import GameState
from snake_rl.visualization.stats_panel import StatsPanel, TrainingStats


class GameRenderer:
    def __init__(self) -> None:
        pygame.init()
        pygame.display.set_caption("RL Snake")
        self._screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        self._game_surface = pygame.Surface((GAME_W, GAME_H))
        self._panel_surface = pygame.Surface((PANEL_W, WINDOW_H))
        self._clock = pygame.time.Clock()
        self._stats_panel = StatsPanel()

    def render_game(self, state: GameState) -> None:
        self._game_surface.fill(COLOUR_BG)
        self._draw_grid()
        self._draw_food(state)
        self._draw_snake(state)
        self._screen.blit(self._game_surface, (0, GAME_TOP_PAD))

    def render_stats(self, stats: TrainingStats) -> None:
        self._stats_panel.draw(self._panel_surface, stats)
        self._screen.blit(self._panel_surface, (GAME_W, 0))

    def update_display(self) -> None:
        pygame.display.flip()

    def tick(self, fps: int) -> None:
        self._clock.tick(fps)

    def should_quit(self) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return True
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return True
        return False

    def close(self) -> None:
        pygame.quit()

    def _draw_grid(self) -> None:
        for col in range(GRID_COLS + 1):
            x = col * CELL_PX
            pygame.draw.line(self._game_surface, COLOUR_GRID, (x, 0), (x, GAME_H))
        for row in range(GRID_ROWS + 1):
            y = row * CELL_PX
            pygame.draw.line(self._game_surface, COLOUR_GRID, (0, y), (GAME_W, y))

    def _draw_food(self, state: GameState) -> None:
        col, row = state.food
        rect = pygame.Rect(col * CELL_PX + 2, row * CELL_PX + 2, CELL_PX - 4, CELL_PX - 4)
        pygame.draw.ellipse(self._game_surface, COLOUR_FOOD, rect)

    def _draw_snake(self, state: GameState) -> None:
        for i, (col, row) in enumerate(state.snake):
            colour = COLOUR_SNAKE_HEAD if i == 0 else COLOUR_SNAKE_BODY
            margin = 1 if i == 0 else 3
            rect = pygame.Rect(
                col * CELL_PX + margin,
                row * CELL_PX + margin,
                CELL_PX - margin * 2,
                CELL_PX - margin * 2,
            )
            pygame.draw.rect(self._game_surface, colour, rect, border_radius=4 if i == 0 else 2)
