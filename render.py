"""그리기: 시뮬레이션 상태를 화면에 표시한다.

물리 좌표(m, y는 위쪽이 +)를 픽셀 좌표(px, y는 아래쪽이 +)로 바꾸는 일은 여기서만 한다.
"""

import math

import numpy as np
import pygame

import config

# ---------------------------------------------------------------- 색
BACKGROUND = (24, 27, 33)
PANEL_BG = (232, 239, 246)
DIVIDER = (24, 27, 33)
ARROW = (70, 130, 200)
DUST = (78, 86, 102)
TITLE = (30, 36, 46)
HUD_TEXT = (220, 226, 234)
HUD_DIM = (140, 150, 165)
GRAPH_FRAME = (60, 66, 78)
GRAPH_BASE = (110, 120, 136)
GRAPH_LINE = (120, 190, 255)

ARROW_HEAD_PX = 5.0
ARROW_HEAD_ANGLE = math.radians(28.0)


def world_to_px(points: np.ndarray) -> np.ndarray:
    """(N, 2) 물리 좌표 [m] -> (N, 2) 화면 하나 안의 픽셀 좌표."""
    px = np.empty_like(points, dtype=float)
    px[:, 0] = points[:, 0] * config.PX_PER_M
    px[:, 1] = config.PANEL_SIZE - points[:, 1] * config.PX_PER_M
    return px


def load_font(size: int, bold: bool = False) -> pygame.font.Font:
    """한글이 나오는 시스템 글꼴을 찾고, 없으면 pygame 기본 글꼴을 쓴다."""
    for name in ("malgungothic", "applesdgothicneo", "nanumgothic"):
        path = pygame.font.match_font(name, bold=bold)
        if path:
            return pygame.font.Font(path, size)
    return pygame.font.Font(None, size)


class Renderer:
    def __init__(self, screen: pygame.Surface) -> None:
        self.screen = screen
        size = config.PANEL_SIZE
        self.panels = [pygame.Surface((size, size)), pygame.Surface((size, size))]
        self.font = load_font(15)
        self.title_font = load_font(19, bold=True)
        self._title_cache: dict[str, pygame.Surface] = {}

        # 먼지 점 하나 (3x3 px). 수백 개를 fblits로 한 번에 찍는다.
        self.dust_dot = pygame.Surface((3, 3))
        self.dust_dot.fill(DUST)

        # 바람 화살표를 그릴 위치: 화면을 ARROW_COUNT x ARROW_COUNT로 나눈 칸의 중심
        spacing = config.WORLD_SIZE / config.ARROW_COUNT
        centers = (np.arange(config.ARROW_COUNT) + 0.5) * spacing
        grid_x, grid_y = np.meshgrid(centers, centers)
        self.arrow_points = np.column_stack([grid_x.ravel(), grid_y.ravel()])
        self.arrow_px = world_to_px(self.arrow_points)

    # ------------------------------------------------------------ 전체
    def draw(self, scenes, gust, gust_history, fps: float, show_arrows: bool,
             message: str = "") -> None:
        self.screen.fill(BACKGROUND)
        for index, (scene, panel) in enumerate(zip(scenes, self.panels)):
            self._draw_panel(panel, scene, show_arrows)
            self.screen.blit(panel, (index * config.PANEL_SIZE, 0))
        pygame.draw.line(self.screen, DIVIDER,
                         (config.PANEL_SIZE, 0), (config.PANEL_SIZE, config.PANEL_SIZE), 3)
        self._draw_hud(gust, gust_history, fps, message)

    # ------------------------------------------------------------ 화면 하나
    def _draw_panel(self, panel: pygame.Surface, scene, show_arrows: bool) -> None:
        panel.fill(PANEL_BG)
        if show_arrows:
            self._draw_arrows(panel, scene.wind)
        self._draw_dust(panel, scene.dust)
        self._draw_title(panel, scene.title)

    def _draw_title(self, panel: pygame.Surface, title: str) -> None:
        """제목 글자 뒤에 반투명 띠를 깔아 화살표·입자 위에서도 잘 읽히게 한다."""
        if title not in self._title_cache:
            text = self.title_font.render(title, True, TITLE)
            box = pygame.Surface((text.get_width() + 16, text.get_height() + 8), pygame.SRCALPHA)
            box.fill((*PANEL_BG, 215))
            box.blit(text, (8, 4))
            self._title_cache[title] = box
        panel.blit(self._title_cache[title], (6, 6))

    def _draw_arrows(self, panel: pygame.Surface, wind) -> None:
        velocity = wind.velocity_at(self.arrow_points)
        speed = np.linalg.norm(velocity, axis=1)
        length = np.minimum(speed * config.ARROW_PX_PER_MPS, config.ARROW_MAX_PX)

        # 화면 좌표에서의 방향 (y축이 뒤집혀 있으므로 vy 부호를 바꾼다)
        safe_speed = np.where(speed > 1e-9, speed, 1.0)
        direction = np.column_stack([velocity[:, 0], -velocity[:, 1]]) / safe_speed[:, None]

        # 화살표가 칸 중심을 가운데로 두도록 앞뒤로 절반씩 뻗는다.
        half = direction * (length / 2.0)[:, None]
        starts = self.arrow_px - half
        ends = self.arrow_px + half

        # 화살촉: 진행 반대 방향을 좌우로 조금 돌린 두 선. 회전은 한 번에 배열로 계산한다.
        back = -direction
        cos_a, sin_a = math.cos(ARROW_HEAD_ANGLE), math.sin(ARROW_HEAD_ANGLE)
        wing_left = ends + ARROW_HEAD_PX * np.column_stack(
            [back[:, 0] * cos_a - back[:, 1] * sin_a, back[:, 0] * sin_a + back[:, 1] * cos_a])
        wing_right = ends + ARROW_HEAD_PX * np.column_stack(
            [back[:, 0] * cos_a + back[:, 1] * sin_a, -back[:, 0] * sin_a + back[:, 1] * cos_a])

        # numpy 값을 하나씩 꺼내면 느리므로 파이썬 리스트로 바꾼 뒤 그린다.
        visible = length >= 2.0
        for start, end, left, right in zip(starts[visible].tolist(), ends[visible].tolist(),
                                           wing_left[visible].tolist(),
                                           wing_right[visible].tolist()):
            pygame.draw.line(panel, ARROW, start, end, 2)
            pygame.draw.line(panel, ARROW, end, left, 2)
            pygame.draw.line(panel, ARROW, end, right, 2)

    def _draw_dust(self, panel: pygame.Surface, dust) -> None:
        corners = (world_to_px(dust.pos) - 1.0).astype(int).tolist()
        panel.fblits([(self.dust_dot, corner) for corner in corners])

    # ------------------------------------------------------------ HUD
    def _draw_hud(self, gust, gust_history, fps: float, message: str) -> None:
        top = config.PANEL_SIZE
        line1 = (f"바람 세기 {gust.base_speed:.1f} m/s    지금 {gust.speed:.1f} m/s"
                 f"    FPS {fps:.0f}")
        line2 = "↑↓ 바람 세기    V 화살표    R 초기화    F12 스크린샷    Esc 종료"
        self.screen.blit(self.font.render(line1, True, HUD_TEXT), (14, top + 14))
        self.screen.blit(self.font.render(line2, True, HUD_DIM), (14, top + 42))
        if message:
            text = self.font.render(message, True, GRAPH_LINE)
            self.screen.blit(text, (520, top + 14))
        self._draw_gust_graph(gust, gust_history)

    def _draw_gust_graph(self, gust, gust_history) -> None:
        """최근 돌풍 세기 변화를 작은 선 그래프로 그린다."""
        rect = pygame.Rect(config.WINDOW_W - 380, config.PANEL_SIZE + 10, 366,
                           config.HUD_H - 20)
        pygame.draw.rect(self.screen, GRAPH_FRAME, rect, 1)
        label = self.font.render(f"돌풍 (최근 {config.GUST_HISTORY_SECONDS:.0f}초)",
                                 True, HUD_DIM)
        self.screen.blit(label, (rect.x - label.get_width() - 10, rect.y + 2))

        values = list(gust_history)
        top_value = max([1.0, gust.base_speed * 1.8, *values])

        def to_y(value: float) -> float:
            return rect.bottom - 3 - (value / top_value) * (rect.height - 6)

        base_y = to_y(gust.base_speed)
        pygame.draw.line(self.screen, GRAPH_BASE, (rect.x + 2, base_y), (rect.right - 3, base_y))
        if len(values) < 2:
            return
        capacity = gust_history.maxlen or len(values)
        step_x = (rect.width - 4) / max(1, capacity - 1)
        start_x = rect.right - 2 - step_x * (len(values) - 1)
        points = [(start_x + i * step_x, to_y(v)) for i, v in enumerate(values)]
        pygame.draw.lines(self.screen, GRAPH_LINE, False, points, 2)
