"""그리기: 시뮬레이션 상태를 화면에 표시한다.

물리 좌표(m, y는 위쪽이 +)를 픽셀 좌표(px, y는 아래쪽이 +)로 바꾸는 일은 여기서만 한다.
"""

import math
import time

import numpy as np
import pygame

import config

HUD_REFRESH_SECONDS = 0.25  # HUD 숫자를 다시 그리는 간격. 한글 글자 그리기가 비싸서 매 프레임 하지 않는다

# ---------------------------------------------------------------- 색
BACKGROUND = (24, 27, 33)
PANEL_BG = (232, 239, 246)
DIVIDER = (24, 27, 33)
ARROW = (70, 130, 200)
DUST = (78, 86, 102)
OBSTACLE = (64, 70, 82)
MOVER = (74, 112, 168)
MOVER_EDGE = (40, 64, 104)
SMOKE = (196, 120, 84)
CURL_CCW = (214, 110, 52)   # 반시계로 도는 곳 (ω > 0)
CURL_CW = (56, 108, 196)    # 시계로 도는 곳 (ω < 0)
CURL_MAX_ALPHA = 0.85
PROBE = (215, 130, 60)
TITLE = (30, 36, 46)
COLOR_KEY = (255, 0, 255)  # 장애물 그림에서 '투명'으로 쓸 색
SMOKE_MAX_ALPHA = 0.75
HUD_TEXT = (220, 226, 234)
HUD_DIM = (140, 150, 165)
GRAPH_FRAME = (60, 66, 78)
GRAPH_BASE = (110, 120, 136)
GRAPH_LINE = (120, 190, 255)
LEAF_COLORS = ((214, 112, 38), (190, 64, 40), (226, 168, 52), (150, 92, 44), (176, 140, 40))

SOLVER_LABELS = {"miccg": "MICCG", "cg": "CG", "jacobi": "Jacobi"}

ARROW_HEAD_PX = 5.0
ARROW_HEAD_ANGLE = math.radians(28.0)
LEAF_THICKNESS = 0.04  # 낙엽을 그릴 때의 두께 [m] (판의 옆모습이라 얇게)

HELP_LINES = (
    ("↑ / ↓", "바람 세기"),
    ("0 ~ 3", "장면: 장애물 없음 · 벽 하나 · 떠 있는 상자 · 틈 있는 벽"),
    ("Space", "낙엽 뿌리기 (누르고 있으면 계속)"),
    ("마우스 왼쪽", "파란 장애물 잡고 끌기 / 빈 곳에서 끌면 벽 칠하기"),
    ("마우스 오른쪽", "벽 지우기"),
    ("M", "파란 장애물 숨기기 / 보이기"),
    ("V / D / C", "바람 화살표 / 연기 / 소용돌이 히트맵 켜고 끄기"),
    ("G", "소용돌이 보정 켜고 끄기 (오른쪽 화면)"),
    ("J", "압력 풀이 바꾸기: MICCG ↔ Jacobi 40회 (비교용)"),
    ("R", "초기화"),
    ("F12", "스크린샷 저장"),
    ("H", "도움말 켜고 끄기"),
    ("Esc", "종료"),
)


def world_to_px(points: np.ndarray) -> np.ndarray:
    """(N, 2) 물리 좌표 [m] -> (N, 2) 화면 하나 안의 픽셀 좌표."""
    px = np.empty_like(points, dtype=float)
    px[:, 0] = points[:, 0] * config.PX_PER_M
    px[:, 1] = config.PANEL_SIZE - points[:, 1] * config.PX_PER_M
    return px


def world_rect_to_px(rect) -> pygame.Rect:
    scale = config.PX_PER_M
    return pygame.Rect(round(rect.x0 * scale), round(config.PANEL_SIZE - rect.y1 * scale),
                       round((rect.x1 - rect.x0) * scale), round((rect.y1 - rect.y0) * scale))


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
        self._obstacle_cache: tuple[int, pygame.Surface] | None = None
        self._help_image: pygame.Surface | None = None
        self._hud_items: list[tuple[pygame.Surface, tuple[int, int]]] = []
        self._hud_time = -math.inf
        self._hud_message = ""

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
    def draw_loading(self, text: str) -> None:
        self.screen.fill(BACKGROUND)
        image = self.title_font.render(text, True, HUD_TEXT)
        self.screen.blit(image, image.get_rect(center=self.screen.get_rect().center))

    def draw(self, scenes, gust, gust_history, fps: float, show_arrows: bool,
             show_smoke: bool, show_curl: bool, show_help: bool, message: str = "") -> None:
        self.screen.fill(BACKGROUND)
        for index, (scene, panel) in enumerate(zip(scenes, self.panels)):
            self._draw_panel(panel, scene, show_arrows, show_smoke, show_curl)
            self.screen.blit(panel, (index * config.PANEL_SIZE, 0))
        pygame.draw.line(self.screen, DIVIDER,
                         (config.PANEL_SIZE, 0), (config.PANEL_SIZE, config.PANEL_SIZE), 3)
        self._draw_hud(scenes, gust, gust_history, fps, message)
        if show_help:
            self._draw_help()

    # ------------------------------------------------------------ 화면 하나
    def _draw_panel(self, panel: pygame.Surface, scene, show_arrows: bool,
                    show_smoke: bool, show_curl: bool) -> None:
        if show_curl:
            self._draw_vorticity(panel, scene.wind.vorticity)
        elif show_smoke:
            self._draw_smoke(panel, scene.wind.smoke)
        else:
            panel.fill(PANEL_BG)
        self._draw_obstacles(panel, scene.obstacles)
        self._draw_probe(panel, scene.obstacles.probe)
        if show_arrows:
            self._draw_arrows(panel, scene.wind)
        self._draw_dust(panel, scene.dust)
        self._draw_leaves(panel, scene.leaves)
        self._draw_title(panel, scene.title)

    @staticmethod
    def _grid_to_surface(rgb: np.ndarray) -> pygame.Surface:
        """(nx, ny, 3) 격자 색 배열 -> pygame 이미지. 격자는 y가 위쪽 +, 화면은 아래쪽 +라서 뒤집는다."""
        return pygame.surfarray.make_surface(np.ascontiguousarray(rgb[:, ::-1]))

    def _draw_smoke(self, panel: pygame.Surface, smoke: np.ndarray) -> None:
        alpha = (np.clip(smoke, 0.0, 1.0) * SMOKE_MAX_ALPHA)[..., None]
        rgb = np.array(PANEL_BG) * (1.0 - alpha) + np.array(SMOKE) * alpha
        image = self._grid_to_surface(rgb.astype(np.uint8))
        size = config.PANEL_SIZE
        panel.blit(pygame.transform.smoothscale(image, (size, size)), (0, 0))

    def _draw_vorticity(self, panel: pygame.Surface, vorticity: np.ndarray) -> None:
        """회전(curl) 히트맵: 반시계로 도는 곳은 주황, 시계로 도는 곳은 파랑, 세기는 진하기."""
        t = np.clip(vorticity / config.VORTICITY_DISPLAY_MAX, -1.0, 1.0)[..., None]
        ccw = np.clip(t, 0.0, 1.0) * CURL_MAX_ALPHA
        cw = np.clip(-t, 0.0, 1.0) * CURL_MAX_ALPHA
        rgb = (np.array(PANEL_BG) * (1.0 - ccw - cw)
               + np.array(CURL_CCW) * ccw + np.array(CURL_CW) * cw)
        image = self._grid_to_surface(rgb.astype(np.uint8))
        size = config.PANEL_SIZE
        panel.blit(pygame.transform.smoothscale(image, (size, size)), (0, 0))

    def _draw_obstacles(self, panel: pygame.Surface, obstacles) -> None:
        """정지 장애물 칸은 모양이 바뀔 때만 그림을 새로 만들고, 끄는 장애물은 매번 그린다."""
        if self._obstacle_cache is None or self._obstacle_cache[0] != obstacles.static_version:
            rgb = np.empty(obstacles.static.shape + (3,), dtype=np.uint8)
            rgb[:] = COLOR_KEY
            rgb[obstacles.static] = OBSTACLE
            size = config.PANEL_SIZE
            image = pygame.transform.scale(self._grid_to_surface(rgb), (size, size))
            image.set_colorkey(COLOR_KEY)
            self._obstacle_cache = (obstacles.static_version, image)
        panel.blit(self._obstacle_cache[1], (0, 0))

        if obstacles.mover_enabled:
            rect = world_rect_to_px(obstacles.mover.rect)
            pygame.draw.rect(panel, MOVER, rect)
            pygame.draw.rect(panel, MOVER_EDGE, rect, 2)

    def _draw_probe(self, panel: pygame.Surface, probe) -> None:
        """바람 그늘을 재는 영역을 테두리로 표시한다."""
        if probe is not None:
            pygame.draw.rect(panel, PROBE, world_rect_to_px(probe), 1)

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
        # 바람이 없는 곳(격자 바람의 고체 안)은 그리지 않는다.
        visible = (length >= 2.0) & ~wind.is_blocked(self.arrow_points)
        for start, end, left, right in zip(starts[visible].tolist(), ends[visible].tolist(),
                                           wing_left[visible].tolist(),
                                           wing_right[visible].tolist()):
            pygame.draw.line(panel, ARROW, start, end, 2)
            pygame.draw.lines(panel, ARROW, False, (left, end, right), 2)

    def _draw_dust(self, panel: pygame.Surface, dust) -> None:
        corners = (world_to_px(dust.pos) - 1.0).astype(int).tolist()
        panel.fblits([(self.dust_dot, corner) for corner in corners])

    def _draw_leaves(self, panel: pygame.Surface, leaves) -> None:
        """낙엽을 가늘고 긴 마름모로 그린다: 두 끝점 + 가운데에서 법선 방향으로 조금 부푼 두 점."""
        if leaves.count == 0:
            return
        ends = leaves.endpoints()                                     # (N, 2, 2)
        normal = np.column_stack([-np.sin(leaves.angle), np.cos(leaves.angle)])
        bulge = normal * (LEAF_THICKNESS / 2.0)
        corners = np.stack([ends[:, 0], leaves.pos + bulge, ends[:, 1], leaves.pos - bulge],
                           axis=1)                                     # (N, 4, 2)
        corners_px = world_to_px(corners.reshape(-1, 2)).reshape(-1, 4, 2).tolist()
        for polygon, color in zip(corners_px, leaves.color.tolist()):
            pygame.draw.polygon(panel, LEAF_COLORS[color], polygon)

    # ------------------------------------------------------------ HUD
    def _draw_hud(self, scenes, gust, gust_history, fps: float, message: str) -> None:
        now = time.perf_counter()
        if now - self._hud_time >= HUD_REFRESH_SECONDS or message != self._hud_message:
            self._hud_items = self._build_hud_text(scenes, gust, fps, message)
            self._hud_time = now
            self._hud_message = message
        for image, position in self._hud_items:
            self.screen.blit(image, position)
        self._draw_gust_graph(gust, gust_history)

    def _build_hud_text(self, scenes, gust, fps: float, message: str):
        """HUD 글자 그림들을 만든다 (0.25초마다)."""
        top = config.PANEL_SIZE
        obstacles = scenes[0].obstacles
        grid = scenes[1].wind

        # 왼쪽 열: 바람·장면 / 격자 계산 / 안내
        left_lines = [f"바람 {gust.base_speed:.1f} m/s (지금 {gust.speed:.1f})    "
                      f"장면 {obstacles.preset_key}: {obstacles.preset_name}"]
        if hasattr(grid, "confinement"):
            left_lines[0] += "    소용돌이 보정 " + ("켬" if grid.confinement else "끔")
        if hasattr(grid, "div_after"):
            solver = SOLVER_LABELS.get(grid.solver, grid.solver)
            left_lines.append(f"격자: 발산 {grid.div_before:.2f} → {grid.div_after:.4f} /s    "
                              f"{solver} {grid.iterations}회    {grid.step_ms:.1f} ms")
        else:
            left_lines.append("")
        left_lines.append(message or f"H 도움말    F12 스크린샷    FPS {fps:.0f}")

        # 가운데 열: 두 화면 비교 수치
        ratios = [scene.shadow_ratio() for scene in scenes]
        spins = [scene.mean_spin() for scene in scenes]
        middle_lines = ["두 화면 비교 (왼쪽 · 오른쪽)"]
        middle_lines.append("벽 뒤 풍속  " + (
            f"{ratios[0]:.0%} · {ratios[1]:.0%}" if None not in ratios else "-"))
        middle_lines.append(f"낙엽 {scenes[0].leaves.count} · {scenes[1].leaves.count}장   "
                            "공중 회전 " + (f"{spins[0]:.1f} · {spins[1]:.1f} rad/s"
                                          if None not in spins else "-"))

        items = []
        for row, text in enumerate(left_lines):
            color = GRAPH_LINE if (row == 2 and message) else (HUD_DIM if row == 2 else HUD_TEXT)
            items.append((self.font.render(text, True, color), (14, top + 6 + 24 * row)))
        for row, text in enumerate(middle_lines):
            color = HUD_DIM if row == 0 else HUD_TEXT
            items.append((self.font.render(text, True, color), (590, top + 6 + 24 * row)))
        label = self.font.render(f"돌풍 (최근 {config.GUST_HISTORY_SECONDS:.0f}초)", True, HUD_DIM)
        items.append((label, (config.WINDOW_W - 300, top + 6)))
        return items

    def _draw_gust_graph(self, gust, gust_history) -> None:
        """최근 돌풍 세기 변화를 작은 선 그래프로 그린다 (세 점마다 하나씩)."""
        rect = pygame.Rect(config.WINDOW_W - 300, config.PANEL_SIZE + 26, 286,
                           config.HUD_H - 34)
        pygame.draw.rect(self.screen, GRAPH_FRAME, rect, 1)

        values = list(gust_history)[::3]
        top_value = max([1.0, gust.base_speed * 1.8, *values])

        def to_y(value: float) -> float:
            return rect.bottom - 3 - (value / top_value) * (rect.height - 6)

        base_y = to_y(gust.base_speed)
        pygame.draw.line(self.screen, GRAPH_BASE, (rect.x + 2, base_y), (rect.right - 3, base_y))
        if len(values) < 2:
            return
        capacity = (gust_history.maxlen or len(gust_history)) // 3
        step_x = (rect.width - 4) / max(1, capacity - 1)
        start_x = rect.right - 2 - step_x * (len(values) - 1)
        points = [(start_x + i * step_x, to_y(v)) for i, v in enumerate(values)]
        pygame.draw.lines(self.screen, GRAPH_LINE, False, points, 2)

    # ------------------------------------------------------------ 도움말
    def _draw_help(self) -> None:
        if self._help_image is None:
            key_width = 130
            row_height = 26
            width, height = 640, 64 + row_height * len(HELP_LINES)
            image = pygame.Surface((width, height), pygame.SRCALPHA)
            image.fill((24, 27, 33, 230))
            image.blit(self.title_font.render("조작 방법", True, HUD_TEXT), (24, 16))
            for row, (key, text) in enumerate(HELP_LINES):
                y = 52 + row_height * row
                image.blit(self.font.render(key, True, GRAPH_LINE), (24, y))
                image.blit(self.font.render(text, True, HUD_TEXT), (24 + key_width, y))
            self._help_image = image
        rect = self._help_image.get_rect(center=(config.WINDOW_W // 2, config.PANEL_SIZE // 2))
        self.screen.blit(self._help_image, rect)
