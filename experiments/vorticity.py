"""소용돌이 보정(vorticity confinement) 세기 ε를 정하는 실험. 화면 없이 돌린다.

    .venv\\Scripts\\python experiments\\vorticity.py

돌풍을 끄고 바람을 3 m/s로 일정하게 둔다. 바람이 일정한데도 장애물 뒤 속도가 출렁이면
소용돌이가 번갈아 떨어져 나가고 있다는 뜻이다(와류 떨어짐). ε마다 다음을 잰다.
- 평균 |ω|: 영역 전체와 장애물 뒤 측정 영역의 회전 세기 (클수록 소용돌이가 살아 있음)
- 출렁임: 장애물 뒤 한 점의 세로 속도 표준편차 (클수록 와류가 떨어져 나감)
- 최대 속도: 값이 폭주하지 않는지 (유입 3 m/s의 몇 배인지)
- 투영 후 발산, 압력 반복 횟수, 한 스텝 시간
결과는 experiments/results/vorticity.md에 저장한다.
"""

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np

import config

# 돌풍을 꺼서 들어오는 바람을 일정하게 한다 (출렁임이 돌풍 때문이 아니게).
config.GUST_WAVES = ()
config.GUST_NOISE_STRENGTH = 0.0

import kernels  # noqa: E402  (config를 바꾼 뒤에 불러온다)
from main import World  # noqa: E402

EPSILONS = (0.0, 2.0, 5.0, 10.0, 20.0, 40.0)
SCENES = {"2": ("떠 있는 상자", (3.4, 3.2)), "1": ("벽 하나", (3.0, 1.6))}
SECONDS = 15.0
MEASURE_LAST = 5.0


def run(preset: str, epsilon: float, probe_point) -> dict:
    world = World(3.0, preset)
    grid = world.scenes[1].wind
    grid.epsilon = epsilon
    grid.confinement = epsilon > 0.0
    probe = np.array([probe_point])
    region = world.obstacles.probe_points

    steps = int(SECONDS / config.DT)
    measure_from = steps - int(MEASURE_LAST / config.DT)
    vy_series, mean_all, mean_region, max_speed, divs, iters, times = [], [], [], [], [], [], []
    for step in range(steps):
        world.step(config.DT)
        if step < measure_from:
            continue
        omega = grid.vorticity
        mean_all.append(np.abs(omega[omega != 0.0]).mean())
        mean_region.append(np.abs(_sample_omega(grid, region)).mean())
        vy_series.append(grid.velocity_at(probe)[0, 1])
        speed = max(np.abs(grid.faces[0]).max(), np.abs(grid.faces[1]).max())
        max_speed.append(speed)
        divs.append(grid.div_after)
        iters.append(grid.iterations)
        times.append(grid.step_ms)
    return {
        "mean_all": float(np.mean(mean_all)),
        "mean_region": float(np.mean(mean_region)),
        "wobble": float(np.std(vy_series)),
        "max_speed": float(np.max(max_speed)),
        "div": float(np.max(divs)),
        "iters": float(np.mean(iters)),
        "ms": float(np.mean(times)),
    }


def _sample_omega(grid, points: np.ndarray) -> np.ndarray:
    """칸 중심의 ω를 점들에서 읽는다 (가장 가까운 칸)."""
    index = np.clip(np.floor(points / grid.h).astype(int), 0, grid.shape[0] - 1)
    return grid.vorticity[index[:, 0], index[:, 1]]


def main() -> None:
    kernels.warmup()
    lines = ["# 소용돌이 보정 세기 ε 실험", "",
             f"바람 3 m/s 일정(돌풍 끔), {SECONDS:.0f}초 돌린 뒤 마지막 {MEASURE_LAST:.0f}초를 잰다.", ""]
    started = time.perf_counter()
    for preset, (name, probe_point) in SCENES.items():
        lines += [f"## 장면 {preset}: {name} (출렁임 측정점 {probe_point})", "",
                  "| ε | 평균 \\|ω\\| 전체 [1/s] | 평균 \\|ω\\| 측정 영역 [1/s] | 출렁임 (v_y 표준편차) [m/s] "
                  "| 최대 속도 [m/s] | 투영 후 발산 [1/s] | 압력 반복 | 한 스텝 [ms] |",
                  "|---|---|---|---|---|---|---|---|"]
        for epsilon in EPSILONS:
            r = run(preset, epsilon, probe_point)
            row = (f"| {epsilon:g} | {r['mean_all']:.2f} | {r['mean_region']:.2f} | {r['wobble']:.3f} "
                   f"| {r['max_speed']:.2f} | {r['div']:.4f} | {r['iters']:.1f} | {r['ms']:.2f} |")
            lines.append(row)
            print(f"[{name}] eps={epsilon:g}: {row}", flush=True)
        lines.append("")
    lines.append(f"걸린 시간: {time.perf_counter() - started:.0f}초")
    out = ROOT / "experiments" / "results" / "vorticity.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
