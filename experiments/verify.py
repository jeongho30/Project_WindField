"""보고서용 핵심 수치를 한 번에 다시 잰다. 화면 없이 돌린다.

    .venv\\Scripts\\python experiments\\verify.py

지금 설정(config.py, 소용돌이 보정 포함)으로 다음을 재서 experiments/results/verify.md에 저장한다.
1. 장애물이 없을 때 격자 바람이 균일 바람과 같은가
2. 투영 전후의 최대 발산, 압력 반복 횟수, 한 스텝 시간 (벽 하나)
3. 벽 뒤 풍속 비율 (왼쪽, 오른쪽)
4. 공중 낙엽 평균 회전, 벽 앞에 멈춘 낙엽 (낙엽을 계속 뿌리며 20초)
5. 낙엽 끝점이 고체 안에 박힌 개수
6. 끄는 장애물(2 m/s) 바로 앞 공기 속도
7. 종단속도 (이론값과 비교)
8. 한 프레임 시간 (물리 + 화살표·연기 그리기)
"""

import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pygame

import config
import kernels
import leaf_physics
from main import World
from render import Renderer


def clear_leaves(world: World) -> None:
    for scene in world.scenes:
        scene.leaves._keep(np.zeros(scene.leaves.count, dtype=bool))


def penetrations(world: World) -> int:
    obs = world.obstacles
    count = 0
    for scene in world.scenes:
        for p in scene.leaves.endpoints().reshape(-1, 2):
            hit, _, _, depth, _, _ = leaf_physics.find_contact(
                p[0], p[1], obs.solid, obs.solid_velocity, obs.h, config.WORLD_SIZE)
            count += int(hit and depth > 1e-3)
    return count


def main() -> None:
    kernels.warmup()
    leaf_physics.warmup()
    rows = []

    # 1. 장애물 없음 (끄는 장애물도 숨긴다)
    world = World(3.0, "0")
    world.obstacles.set_mover_enabled(False)
    for _ in range(int(5 / config.DT)):
        world.step(config.DT)
    grid = world.scenes[1].wind
    diff = max(np.abs(grid.faces[0] - world.gust.speed).max(), np.abs(grid.faces[1]).max())
    rows.append(("장애물 없을 때 격자 바람과 균일 바람의 최대 차이", f"{diff:.1e} m/s"))

    # 2~5. 벽 하나 + 낙엽을 계속 뿌리며 20초
    world = World(3.0, "1")
    grid = world.scenes[1].wind
    before, after, iters, ms, spins, worst_pen = [], [], [], [], [[], []], 0
    for step in range(int(20 / config.DT)):
        if step % int(0.5 / config.DT) == 0 and step < int(14 / config.DT):
            world.spawn_leaves()
        world.step(config.DT)
        if step >= 60:
            before.append(grid.div_before)
            after.append(grid.div_after)
            iters.append(grid.iterations)
            ms.append(grid.step_ms)
        for i, scene in enumerate(world.scenes):
            spin = scene.mean_spin()
            if spin is not None:
                spins[i].append(spin)
        if step % 30 == 0:
            worst_pen = max(worst_pen, penetrations(world))
    ratios = [scene.shadow_ratio() for scene in world.scenes]
    rows.append(("투영 전 최대 발산 평균 (최대)", f"{np.mean(before):.1f} ({np.max(before):.1f}) /s"))
    rows.append(("투영 후 최대 발산 평균 (최대)", f"{np.mean(after):.4f} ({np.max(after):.4f}) /s"))
    rows.append(("압력 반복 평균 (최대)", f"{np.mean(iters):.1f} ({np.max(iters):.0f})회"))
    rows.append(("격자 한 스텝 평균 (최대)", f"{np.mean(ms):.2f} ({np.max(ms):.2f}) ms"))
    rows.append(("벽 뒤 풍속 비율 (마지막 순간) 왼쪽 · 오른쪽", f"{ratios[0]:.0%} · {ratios[1]:.0%}"))
    rows.append(("공중 낙엽 평균 회전 왼쪽 · 오른쪽",
                 f"{np.mean(spins[0]):.2f} · {np.mean(spins[1]):.2f} rad/s"))
    fronts = []
    for scene in world.scenes:
        leaves = scene.leaves
        resting = np.linalg.norm(leaves.vel, axis=1) < 0.3
        x = leaves.pos[:, 0]
        fronts.append(int(np.sum(resting & (x > 1.3) & (x < 2.0))))
    rows.append(("벽 앞에 멈춘 낙엽 (20초) 왼쪽 · 오른쪽", f"{fronts[0]} · {fronts[1]}장"))
    rows.append(("고체 안에 1 mm 넘게 박힌 끝점 (최대)", f"{worst_pen}개"))

    # 벽 뒤 풍속 비율의 시간 평균 (돌풍 때문에 순간값이 출렁이므로)
    world = World(3.0, "1")
    shadow = [[], []]
    for step in range(int(15 / config.DT)):
        world.step(config.DT)
        if step >= int(5 / config.DT):
            for i, scene in enumerate(world.scenes):
                r = scene.shadow_ratio()
                if r is not None:
                    shadow[i].append(r)
    rows.append(("벽 뒤 풍속 비율 (5~15초 평균) 왼쪽 · 오른쪽",
                 f"{np.mean(shadow[0]):.0%} · {np.mean(shadow[1]):.0%}"))

    # 6. 끄는 장애물이 공기를 미는가 (바람 없음)
    world = World(0.0, "0")
    clear_leaves(world)
    mover = world.obstacles.mover
    mover.x, mover.y = 1.0, 2.0
    world.obstacles.update(config.DT)
    for step in range(int(1.0 / config.DT)):
        mover.target = (1.0 + 2.0 * (step + 1) * config.DT, 2.0)
        world.step(config.DT)
    ahead = np.array([[mover.x + mover.width + 0.15, mover.y + mover.height / 2]])
    pushed = [scene.wind.velocity_at(ahead)[0, 0] for scene in world.scenes]
    rows.append(("끄는 장애물(2 m/s) 바로 앞 공기 왼쪽 · 오른쪽", f"{pushed[0]:.2f} · {pushed[1]:.2f} m/s"))

    # 7. 종단속도
    world = World(0.0, "0")
    clear_leaves(world)
    for scene in world.scenes:
        scene.leaves.spawn(np.array([[3.2, 5.5]]), np.array([0.0]), np.array([0.0]), np.array([0]))
    for _ in range(int(2.0 / config.DT)):
        world.step(config.DT)
    area = config.LEAF_LENGTH * config.LEAF_WIDTH
    theory = math.sqrt(2 * config.LEAF_MASS * config.GRAVITY
                       / (config.AIR_DENSITY * config.LEAF_DRAG_NORMAL * area))
    sims = [-scene.leaves.vel[0, 1] for scene in world.scenes]
    rows.append(("종단속도 이론 · 왼쪽 · 오른쪽", f"{theory:.3f} · {sims[0]:.3f} · {sims[1]:.3f} m/s"))

    # 8. 한 프레임 시간 (낙엽 약 50장)
    pygame.init()
    screen = pygame.display.set_mode((config.WINDOW_W, config.WINDOW_H))
    renderer = Renderer(screen)
    world = World(3.0, "1")
    for _ in range(4):
        world.spawn_leaves()
    for _ in range(120):
        world.step(config.DT)
    for label, smoke in (("화살표", False), ("화살표·연기", True)):
        t0 = time.perf_counter()
        for _ in range(120):
            world.step(config.DT)
            renderer.draw(world.scenes, world.gust, world.gust_history, 60.0, True, smoke, False, False)
        frame = (time.perf_counter() - t0) / 120 * 1000
        rows.append((f"한 프레임 (물리 + {label} 그리기)", f"{frame:.1f} ms"))

    lines = ["# 핵심 수치 검증", "",
             f"소용돌이 보정: {'켬' if config.VORTICITY_ENABLED else '끔'} (ε = {config.VORTICITY_EPSILON:g}), "
             f"압력 풀이: {config.PRESSURE_SOLVER}", "",
             "| 항목 | 값 |", "|---|---|"]
    lines += [f"| {name} | {value} |" for name, value in rows]
    out = ROOT / "experiments" / "results" / "verify.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for name, value in rows:
        print(f"{name}: {value}")
    print("saved", out)


if __name__ == "__main__":
    main()
