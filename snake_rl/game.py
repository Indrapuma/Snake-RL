from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum

import pygame


class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4


@dataclass(frozen=True)
class Point:
    x: int
    y: int


@dataclass
class GameConfig:
    cell_size: int = 20
    board_width: int = 400
    board_height: int = 400
    hud_height: int = 80
    training_fps: int = 240
    demo_fps: int = 12
    step_penalty: float = -0.05
    max_idle_factor: int = 100
    background_color: tuple[int, int, int] = (17, 20, 28)
    panel_color: tuple[int, int, int] = (28, 35, 46)
    grid_color: tuple[int, int, int] = (33, 41, 54)
    snake_head_color: tuple[int, int, int] = (245, 205, 88)
    snake_tail_start: tuple[int, int, int] = (93, 214, 126)
    snake_tail_end: tuple[int, int, int] = (38, 126, 255)
    food_color: tuple[int, int, int] = (255, 106, 107)
    text_color: tuple[int, int, int] = (244, 245, 247)
    muted_text_color: tuple[int, int, int] = (169, 176, 189)
    overlay_color: tuple[int, int, int] = (83, 190, 244)


@dataclass
class GameStats:
    generation: int = 1
    score: int = 0
    best_record: int = 0
    history: list[float] = field(default_factory=list)


@dataclass
class StepResult:
    reward: float
    done: bool
    score: int


class SnakeGameAI:
    def __init__(
        self,
        config: GameConfig | None = None,
        render: bool = True,
        caption: str = "Snake RL",
    ) -> None:
        self.config = config or GameConfig()
        self.render_enabled = render
        self.caption = caption
        self.width = self.config.board_width
        self.height = self.config.board_height
        self.total_height = self.height + self.config.hud_height
        self.stats = GameStats()
        self._pygame_ready = False
        self.display: pygame.Surface | None = None
        self.clock: pygame.time.Clock | None = None
        self.head_font: pygame.font.Font | None = None
        self.body_font: pygame.font.Font | None = None
        self.mode = "demo"
        self.frame_iteration = 0
        self._init_pygame()
        self.reset()

    def _init_pygame(self) -> None:
        if self._pygame_ready:
            return
        pygame.init()
        pygame.font.init()
        if self.render_enabled:
            self.display = pygame.display.set_mode((self.width, self.total_height))
            pygame.display.set_caption(self.caption)
        self.clock = pygame.time.Clock()
        self.head_font = pygame.font.SysFont("consolas", 22, bold=True)
        self.body_font = pygame.font.SysFont("consolas", 16)
        self._pygame_ready = True

    def reset(self) -> None:
        center_x = self.width // 2
        center_y = self.height // 2
        block = self.config.cell_size
        self.direction = Direction.RIGHT
        self.head = Point(center_x, center_y)
        self.snake = [
            self.head,
            Point(center_x - block, center_y),
            Point(center_x - (2 * block), center_y),
        ]
        self.score = 0
        self.food: Point | None = None
        self.frame_iteration = 0
        self._place_food()

    def set_generation(self, generation: int) -> None:
        self.stats.generation = generation

    def set_history(self, history: list[float]) -> None:
        self.stats.history = history[-40:]

    def set_mode(self, mode: str) -> None:
        if mode not in {"training", "demo"}:
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode

    def _place_food(self) -> None:
        block = self.config.cell_size
        while True:
            x = random.randint(0, (self.width - block) // block) * block
            y = random.randint(0, (self.height - block) // block) * block
            candidate = Point(x, y)
            if candidate not in self.snake:
                self.food = candidate
                return

    def play_step(self, action: list[int] | tuple[int, int, int]) -> StepResult:
        self.frame_iteration += 1
        self._handle_events()
        self._move(action)
        self.snake.insert(0, self.head)

        reward = self.config.step_penalty
        done = False
        if self.is_collision() or self.frame_iteration > self.config.max_idle_factor * len(self.snake):
            done = True
            reward = -10.0
            self.stats.best_record = max(self.stats.best_record, self.score)
            if self.render_enabled and self.display is not None:
                self._update_ui()
                assert self.clock is not None
                self.clock.tick(self._current_fps())
            return StepResult(reward=reward, done=done, score=self.score)

        if self.head == self.food:
            self.score += 1
            reward = 10.0
            self._place_food()
        else:
            self.snake.pop()

        self.stats.score = self.score
        self.stats.best_record = max(self.stats.best_record, self.score)

        if self.render_enabled and self.display is not None:
            self._update_ui()
            assert self.clock is not None
            fps = self.config.training_fps if self.mode == "training" else self.config.demo_fps
            self.clock.tick(fps)

        return StepResult(reward=reward, done=done, score=self.score)

    def is_collision(self, point: Point | None = None) -> bool:
        point = point or self.head
        if point.x < 0 or point.x >= self.width or point.y < 0 or point.y >= self.height:
            return True
        return point in self.snake[1:]

    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise SystemExit(0)

    def _move(self, action: list[int] | tuple[int, int, int]) -> None:
        clockwise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        current_index = clockwise.index(self.direction)

        if list(action) == [1, 0, 0]:
            next_direction = clockwise[current_index]
        elif list(action) == [0, 1, 0]:
            next_direction = clockwise[(current_index + 1) % 4]
        else:
            next_direction = clockwise[(current_index - 1) % 4]

        self.direction = next_direction

        x = self.head.x
        y = self.head.y
        block = self.config.cell_size
        if self.direction == Direction.RIGHT:
            x += block
        elif self.direction == Direction.LEFT:
            x -= block
        elif self.direction == Direction.DOWN:
            y += block
        elif self.direction == Direction.UP:
            y -= block

        self.head = Point(x, y)

    def _update_ui(self) -> None:
        assert self.display is not None
        self.display.fill(self.config.background_color)
        self._draw_board()
        self._draw_snake()
        self._draw_food()
        self._draw_hud()
        pygame.display.flip()

    def _draw_board(self) -> None:
        assert self.display is not None
        block = self.config.cell_size
        for x in range(0, self.width, block):
            pygame.draw.line(
                self.display,
                self.config.grid_color,
                (x, self.config.hud_height),
                (x, self.total_height),
                1,
            )
        for y in range(self.config.hud_height, self.total_height, block):
            pygame.draw.line(self.display, self.config.grid_color, (0, y), (self.width, y), 1)

    def _draw_snake(self) -> None:
        assert self.display is not None
        block = self.config.cell_size
        for index, segment in enumerate(self.snake):
            rect = pygame.Rect(segment.x, segment.y + self.config.hud_height, block, block)
            if index == 0:
                color = self.config.snake_head_color
            else:
                color = self._blend_tail_color(index - 1, max(len(self.snake) - 2, 1))
            pygame.draw.rect(self.display, color, rect, border_radius=6)
            inset = rect.inflate(-8, -8)
            pygame.draw.rect(self.display, (239, 243, 252), inset, width=1, border_radius=4)

    def _blend_tail_color(self, index: int, span: int) -> tuple[int, int, int]:
        ratio = index / max(span, 1)
        start = self.config.snake_tail_start
        end = self.config.snake_tail_end
        return tuple(int(start[i] + (end[i] - start[i]) * ratio) for i in range(3))

    def _draw_food(self) -> None:
        assert self.display is not None
        assert self.food is not None
        block = self.config.cell_size
        rect = pygame.Rect(self.food.x, self.food.y + self.config.hud_height, block, block)
        pygame.draw.rect(self.display, self.config.food_color, rect, border_radius=8)
        highlight = rect.inflate(-10, -10)
        pygame.draw.rect(self.display, (255, 212, 212), highlight, border_radius=6)

    def _draw_hud(self) -> None:
        assert self.display is not None
        assert self.head_font is not None
        assert self.body_font is not None
        panel = pygame.Rect(0, 0, self.width, self.config.hud_height)
        pygame.draw.rect(self.display, self.config.panel_color, panel)
        pygame.draw.line(
            self.display,
            self.config.grid_color,
            (0, self.config.hud_height - 1),
            (self.width, self.config.hud_height - 1),
            1,
        )

        title = self.head_font.render("Snake RL", True, self.config.text_color)
        meta = self.body_font.render(
            f"Gen {self.stats.generation:03d}  Score {self.score:02d}  Best {self.stats.best_record:02d}",
            True,
            self.config.text_color,
        )
        mode_text = self.body_font.render(
            f"Mode: {self.mode.title()}  FPS: {self._current_fps()}",
            True,
            self.config.muted_text_color,
        )
        self.display.blit(title, (12, 8))
        self.display.blit(meta, (12, 34))
        self.display.blit(mode_text, (12, 54))
        self._draw_performance_overlay()

    def _draw_performance_overlay(self) -> None:
        assert self.display is not None
        history = self.stats.history
        if len(history) < 2:
            return
        overlay_rect = pygame.Rect(self.width - 128, 12, 108, 52)
        pygame.draw.rect(self.display, (19, 24, 32), overlay_rect, border_radius=10)
        pygame.draw.rect(self.display, self.config.grid_color, overlay_rect, width=1, border_radius=10)
        values = history[-20:]
        minimum = min(values)
        maximum = max(values)
        span = max(maximum - minimum, 1.0)
        step_x = overlay_rect.width / max(len(values) - 1, 1)
        points = []
        for index, value in enumerate(values):
            x = overlay_rect.x + (index * step_x)
            normalized = (value - minimum) / span
            y = overlay_rect.bottom - 8 - (normalized * (overlay_rect.height - 16))
            points.append((x, y))
        if len(points) > 1:
            pygame.draw.lines(self.display, self.config.overlay_color, False, points, 2)

    def _current_fps(self) -> int:
        return self.config.training_fps if self.mode == "training" else self.config.demo_fps

    def close(self) -> None:
        pygame.quit()
