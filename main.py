"""프로그램 시작점: pygame 루프, 입력 처리, 고정 시간 간격 물리 진행."""

import collections
import datetime
import os

import numpy as np
import pygame

import config
import kernels
from gust import Gust
from obstacles import Obstacles
from render import Renderer
from scene import Scene
from wind_grid import GridWind
from wind_uniform import UniformWind

RANDOM_SEED = 2026
MESSAGE_SECONDS = 2.0
DEFAULT_PRESET = "1"
PRESET_KEYS = {pygame.K_0: "0", pygame.K_1: "1", pygame.K_2: "2", pygame.K_3: "3"}


def create_world(base_speed: float, preset_key: str = DEFAULT_PRESET):
    """돌풍 신호, 공유 장애물, 좌우 화면을 새로 만든다.

    두 화면은 같은 돌풍과 같은 장애물을 쓰고, 물체는 같은 시드로 똑같이 시작한다.
    """
    gust = Gust(base_speed, np.random.default_rng(RANDOM_SEED))
    obstacles = Obstacles()
    obstacles.load_preset(preset_key)
    left = Scene(UniformWind(gust), obstacles, seed=RANDOM_SEED)
    right = Scene(GridWind(gust, obstacles), obstacles, seed=RANDOM_SEED)
    history = collections.deque(maxlen=int(config.GUST_HISTORY_SECONDS / config.DT))
    return gust, obstacles, [left, right], history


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

    gust, obstacles, scenes, gust_history = create_world(config.WIND_BASE_SPEED)
    show_arrows = True
    show_smoke = False
    message, message_time_left = "", 0.0
    accumulator = 0.0
    running = True

    while running:
        frame_seconds = clock.tick(config.FPS_LIMIT) / 1000.0

        # ---------------------------------------------------- 입력
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_UP:
                    gust.change_base_speed(+config.WIND_SPEED_STEP)
                elif event.key == pygame.K_DOWN:
                    gust.change_base_speed(-config.WIND_SPEED_STEP)
                elif event.key == pygame.K_v:
                    show_arrows = not show_arrows
                elif event.key == pygame.K_d:
                    show_smoke = not show_smoke
                elif event.key in PRESET_KEYS:
                    obstacles.load_preset(PRESET_KEYS[event.key])
                elif event.key == pygame.K_r:
                    # 초기화해도 사용자가 정한 바람 세기와 장면은 유지한다.
                    gust, obstacles, scenes, gust_history = create_world(
                        gust.base_speed, obstacles.preset_key)
                    accumulator = 0.0
                elif event.key == pygame.K_F12:
                    path = save_screenshot(screen)
                    message, message_time_left = f"저장: {path}", MESSAGE_SECONDS

        # ---------------------------------------------------- 물리 (고정 dt)
        # 화면 프레임 시간과 상관없이 항상 같은 dt로 물리를 진행한다.
        # 프레임이 크게 밀려도 한 번에 따라잡는 양을 제한해서 멈춤 현상을 막는다.
        accumulator += min(frame_seconds, config.MAX_STEPS_PER_FRAME * config.DT)
        while accumulator >= config.DT:
            gust.step(config.DT)
            gust_history.append(gust.speed)
            for scene in scenes:
                scene.step(config.DT)
            accumulator -= config.DT

        # ---------------------------------------------------- 그리기
        message_time_left = max(0.0, message_time_left - frame_seconds)
        renderer.draw(scenes, gust, gust_history, clock.get_fps(), show_arrows, show_smoke,
                      message if message_time_left > 0.0 else "")
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
