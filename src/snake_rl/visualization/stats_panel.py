from __future__ import annotations

from dataclasses import dataclass, field

import pygame

from snake_rl.config.constants import (
    COLOUR_CHART_LOSS,
    COLOUR_CHART_SCORE,
    COLOUR_PANEL_BG,
    COLOUR_PANEL_BORDER,
    COLOUR_TEXT,
    COLOUR_TEXT_DIM,
    PANEL_W,
    WINDOW_H,
)


@dataclass
class TrainingStats:
    episode: int = 0
    score: int = 0
    record: int = 0
    epsilon: float = 1.0
    avg_score: float = 0.0
    score_history: list[float] = field(default_factory=list)
    loss_history: list[float] = field(default_factory=list)


class StatsPanel:
    _PADDING = 16
    _FONT_LARGE = 18
    _FONT_SMALL = 14

    def __init__(self) -> None:
        self._font_large = pygame.font.SysFont("monospace", self._FONT_LARGE, bold=True)
        self._font_small = pygame.font.SysFont("monospace", self._FONT_SMALL)

    def draw(self, surface: pygame.Surface, stats: TrainingStats) -> None:
        surface.fill(COLOUR_PANEL_BG)
        pygame.draw.line(surface, COLOUR_PANEL_BORDER, (0, 0), (0, WINDOW_H), 2)

        p = self._PADDING
        y = p

        y = self._draw_stat(surface, "Episode", str(stats.episode), y)
        y = self._draw_stat(surface, "Score", str(stats.score), y)
        y = self._draw_stat(surface, "Record", str(stats.record), y)
        y = self._draw_stat(surface, "Epsilon", f"{stats.epsilon:.4f}", y)
        y = self._draw_stat(surface, "Avg Score", f"{stats.avg_score:.2f}", y)

        y += p
        chart_h = 140
        chart_w = PANEL_W - p * 2

        self._draw_chart(
            surface,
            stats.score_history,
            COLOUR_CHART_SCORE,
            pygame.Rect(p, y, chart_w, chart_h),
            "Avg Score (last 100)",
        )
        y += chart_h + p * 2

        self._draw_chart(
            surface,
            stats.loss_history,
            COLOUR_CHART_LOSS,
            pygame.Rect(p, y, chart_w, chart_h),
            "Loss",
        )

    def _draw_stat(self, surface: pygame.Surface, label: str, value: str, y: int) -> int:
        p = self._PADDING
        label_surf = self._font_small.render(label, True, COLOUR_TEXT_DIM)
        value_surf = self._font_large.render(value, True, COLOUR_TEXT)
        surface.blit(label_surf, (p, y))
        surface.blit(value_surf, (p, y + label_surf.get_height() + 2))
        return y + label_surf.get_height() + value_surf.get_height() + p

    def _draw_chart(
        self,
        surface: pygame.Surface,
        data: list[float],
        colour: tuple[int, int, int],
        rect: pygame.Rect,
        label: str,
    ) -> None:
        pygame.draw.rect(surface, (35, 35, 35), rect, border_radius=4)
        pygame.draw.rect(surface, COLOUR_PANEL_BORDER, rect, 1, border_radius=4)

        label_surf = self._font_small.render(label, True, COLOUR_TEXT_DIM)
        surface.blit(label_surf, (rect.x + 4, rect.y + 4))

        if len(data) < 2:
            return

        plot_rect = pygame.Rect(rect.x + 4, rect.y + 22, rect.width - 8, rect.height - 28)
        visible = data[-min(len(data), 200) :]
        min_val = min(visible)
        max_val = max(visible)
        value_range = max_val - min_val if max_val != min_val else 1.0

        def to_pixel(i: int, v: float) -> tuple[int, int]:
            x = plot_rect.x + int(i / (len(visible) - 1) * plot_rect.width)
            y = plot_rect.bottom - int((v - min_val) / value_range * plot_rect.height)
            return x, y

        points = [to_pixel(i, v) for i, v in enumerate(visible)]
        if len(points) >= 2:
            pygame.draw.lines(surface, colour, False, points, 2)
