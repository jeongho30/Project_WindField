"""프로그램 시작점: pygame 루프, 입력 처리, 고정 시간 간격 물리 진행."""

import collections
import datetime
import math
import os

import numpy as np
import pygame

import config
import kernels
import leaf_physics
from gust import Gust
from obstacles import Obstacles
from render import LEAF_COLORS, Renderer
from scene import Scene
from wind_grid import GridWind
from wind_uniform import UniformWind

RANDOM_SEED = 2026
MESSAGE_SECONDS = 2.0
HELP_SECONDS_AT_START = 8.0
DEFAULT_PRESET = "1"
PRESET_KEYS = {pygame.K_0: "0", pygame.K_1: "1", pygame.K_2: "2", pygame.K_3: "3"}


class World:
    """한 번의 시뮬레이션에 필요한 것 전부: 돌풍, 공유 장애물, 좌우 화면."""

    def __init__(self, base_speed: float, preset_key: str = DEFAULT_PRESET) -> None:
        self.gust = Gust(base_speed, np.random.default_rng(RANDOM_SEED))
        self.obstacles = Obstacles()
        self.obstacles.load_preset(preset_key)
        self.scenes = [Scene(UniformWind(self.gust), self.obstacles, seed=RANDOM_SEED),
                       Scene(GridWind(self.gust, self.obstacles), self.obstacles, seed=RANDOM_SEED)]
        self.gust_history = collections.deque(
            maxlen=int(config.GUST_HISTORY_SECONDS / config.DT))
        self._rng = np.random.default_rng(RANDOM_SEED + 1)
        self.spawn_leaves()

    def step(self, dt: float) -> None:
        self.gust.step(dt)
        self.gust_history.append(self.gust.speed)
        self.obstacles.update(dt)
        for scene in self.scenes:
            scene.step(dt)

    def spawn_leaves(self) -> None:
        """낙엽 한 묶음을 두 화면에 똑같이 뿌린다."""
        count = config.LEAF_SPAWN_COUNT
        pos = np.column_stack([self._rng.uniform(*config.LEAF_SPAWN_X, count),
                               self._rng.uniform(*config.LEAF_SPAWN_Y, count)])
        angle = self._rng.uniform(0.0, math.pi, count)
        omega = self._rng.uniform(-3.0, 3.0, count)
        color = self._rng.integers(0, len(LEAF_COLORS), count)
        for scene in self.scenes:
            scene.leaves.spawn(pos, angle, omega, color)


class MouseTool:
    """마우스 입력: 끄는 장애물 잡기, 정지 장애물 칠하기(왼쪽 버튼) / 지우기(오른쪽 버튼).

    두 화면이 장애물을 공유하므로 어느 화면에서 해도 양쪽에 똑같이 반영된다.
    """

    def __init__(self) -> None:
        self.mode: str | None = None   # "drag", "paint", "erase"
        self.grab_offset = (0.0, 0.0)
        self.last_point: tuple[float, float] | None = None

    @staticmethod
    def to_world(screen_pos: tuple[int, int]) -> tuple[float, float] | None:
        """화면 좌표 -> 물리 좌표 [m]. HUD 위면 None."""
        sx, sy = screen_pos
        if sy >= config.PANEL_SIZE:
            return None
        local_x = sx % config.PANEL_SIZE
        return local_x / config.PX_PER_M, (config.PANEL_SIZE - sy) / config.PX_PER_M

    def press(self, button: int, screen_pos, obstacles: Obstacles) -> None:
        point = self.to_world(screen_pos)
        if point is None:
            return
        mover = obstacles.mover
        if button == 1 and obstacles.mover_enabled and mover.contains(*point):
            self.mode = "drag"
            self.grab_offset = (point[0] - mover.x, point[1] - mover.y)
            mover.target = (mover.x, mover.y)
        elif button in (1, 3):
            self.mode = "paint" if button == 1 else "erase"
            self.last_point = point
            obstacles.paint(np.array([point]), self.mode == "paint")

    def move(self, screen_pos, obstacles: Obstacles) -> None:
        if self.mode is None:
            return
        sx, sy = screen_pos
        point = self.to_world((sx, min(sy, config.PANEL_SIZE - 1)))
        if self.mode == "drag":
            obstacles.mover.target = (point[0] - self.grab_offset[0],
                                      point[1] - self.grab_offset[1])
            return
        # 빠르게 그어도 끊기지 않도록 지난 위치와 지금 위치 사이를 촘촘히 칠한다.
        start = np.array(self.last_point)
        end = np.array(point)
        steps = max(1, int(np.linalg.norm(end - start) / (obstacles.h * 0.5)))
        points = start + (end - start) * np.linspace(0.0, 1.0, steps + 1)[:, None]
        obstacles.paint(points, self.mode == "paint")
        self.last_point = point

    def release(self, obstacles: Obstacles) -> None:
        if self.mode == "drag":
            obstacles.mover.target = None
        self.mode = None
        self.last_point = None


def save_screenshot(screen: pygame.Surface) -> str:
    os.makedirs("screenshots", exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join("screenshots", f"shot_{stamp}.png")
    pygame.image.save(screen, path)
    return path


def main() -> None:
    pygame.init()
    screen = pygame.display.set_mode((config.WINDOW_W, config.WINDOW_H))
    pygame.display.set_caption("Wind Field & Air Flow Interaction")
    clock = pygame.time.Clock()
    renderer = Renderer(screen)

    renderer.draw_loading("계산 코드 준비 중... (처음 실행할 때만 몇 초 걸립니다)")
    pygame.display.flip()
    kernels.warmup()
    leaf_physics.warmup()

    world = World(config.WIND_BASE_SPEED)
    mouse = MouseTool()
    show_arrows, show_smoke, show_curl = True, False, False
    # 오른쪽 격자 바람의 비교 실험용 설정. 초기화(R)해도 유지한다.
    grid_settings = {"confinement": config.VORTICITY_ENABLED, "solver": config.PRESSURE_SOLVER,
                     "mover": True}

    def apply_grid_settings() -> None:
        grid = world.scenes[1].wind
        grid.confinement = grid_settings["confinement"]
        grid.solver = grid_settings["solver"]
        world.obstacles.set_mover_enabled(grid_settings["mover"])
    help_time_left = HELP_SECONDS_AT_START
    show_help = True
    message, message_time_left = "", 0.0
    spawn_timer = 0.0
    accumulator = 0.0
    running = True

    while running:
        frame_seconds = clock.tick(config.FPS_LIMIT) / 1000.0

        # ---------------------------------------------------- 입력
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.MOUSEBUTTONDOWN:
                mouse.press(event.button, event.pos, world.obstacles)
            elif event.type == pygame.MOUSEMOTION:
                mouse.move(event.pos, world.obstacles)
            elif event.type == pygame.MOUSEBUTTONUP:
                mouse.release(world.obstacles)
            elif event.type == pygame.KEYDOWN:
                # 도움말은 아무 키나 누르면 닫힌다 (H 키는 켜고 끄기).
                show_help = show_help and event.key == pygame.K_h
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_UP:
                    world.gust.change_base_speed(+config.WIND_SPEED_STEP)
                elif event.key == pygame.K_DOWN:
                    world.gust.change_base_speed(-config.WIND_SPEED_STEP)
                elif event.key == pygame.K_SPACE:
                    world.spawn_leaves()
                    spawn_timer = config.LEAF_SPAWN_INTERVAL
                elif event.key == pygame.K_v:
                    show_arrows = not show_arrows
                elif event.key == pygame.K_d:
                    show_smoke = not show_smoke
                    show_curl = show_curl and not show_smoke   # 배경은 하나만
                elif event.key == pygame.K_c:
                    show_curl = not show_curl
                    show_smoke = show_smoke and not show_curl
                elif event.key == pygame.K_g:
                    grid_settings["confinement"] = not grid_settings["confinement"]
                    apply_grid_settings()
                elif event.key == pygame.K_j:
                    grid_settings["solver"] = "jacobi" if grid_settings["solver"] != "jacobi" else "miccg"
                    apply_grid_settings()
                elif event.key == pygame.K_m:
                    grid_settings["mover"] = not grid_settings["mover"]
                    mouse.release(world.obstacles)
                    apply_grid_settings()
                elif event.key == pygame.K_h:
                    show_help = not show_help
                    help_time_left = math.inf
                elif event.key in PRESET_KEYS:
                    world.obstacles.load_preset(PRESET_KEYS[event.key])
                elif event.key == pygame.K_r:
                    # 초기화해도 사용자가 정한 바람 세기와 장면은 유지한다.
                    world = World(world.gust.base_speed, world.obstacles.preset_key)
                    apply_grid_settings()
                    mouse.release(world.obstacles)
                    accumulator = 0.0
                elif event.key == pygame.K_F12:
                    path = save_screenshot(screen)
                    message, message_time_left = f"저장: {path}", MESSAGE_SECONDS

        # Space를 누르고 있으면 일정 간격으로 계속 뿌린다.
        if pygame.key.get_pressed()[pygame.K_SPACE]:
            spawn_timer -= frame_seconds
            if spawn_timer <= 0.0:
                world.spawn_leaves()
                spawn_timer = config.LEAF_SPAWN_INTERVAL

        # ---------------------------------------------------- 물리 (고정 dt)
        # 화면 프레임 시간과 상관없이 항상 같은 dt로 물리를 진행한다.
        # 프레임이 크게 밀려도 한 번에 따라잡는 양을 제한해서 멈춤 현상을 막는다.
        accumulator += min(frame_seconds, config.MAX_STEPS_PER_FRAME * config.DT)
        while accumulator >= config.DT:
            world.step(config.DT)
            accumulator -= config.DT

        # ---------------------------------------------------- 그리기
        help_time_left -= frame_seconds
        if help_time_left <= 0.0:
            show_help = False
            help_time_left = math.inf
        message_time_left = max(0.0, message_time_left - frame_seconds)
        renderer.draw(world.scenes, world.gust, world.gust_history, clock.get_fps(),
                      show_arrows, show_smoke, show_curl, show_help,
                      message if message_time_left > 0.0 else "")
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
