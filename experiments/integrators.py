"""적분기 비교 실험 (강의 04, 과제 예시 F). 화면 없이 돌린다.

    .venv\\Scripts\\python experiments\\integrators.py

낙엽 모델과 같은 값(config.py)으로, 해석해가 있는 두 문제를 여러 방법으로 풀어 비교한다.

문제 A. 수평으로 놓인 낙엽이 바람 없이 정지 상태에서 떨어진다 (아래쪽을 +로 잡음).
    dv/dt = g − k·v²,   k = ρ·C_n·A / (2m)
    해석해: v(t) = V_t·tanh(g·t / V_t),  y(t) = (V_t² / g)·ln cosh(g·t / V_t),  V_t = √(g / k)
    → 방법마다 오차와 "dt를 반으로 줄이면 오차가 몇 분의 1이 되는지"(차수)를 잰다.

문제 B. 고요한 공기에서 돌던 낙엽이 공기저항으로 느려진다.
    두 끝점의 항력이 만드는 토크로 dω/dt = −c·ω·|ω|,  c = ρ·C_n·A·(L/2)³ / (2I)
    해석해: ω(t) = ω₀ / (1 + c·ω₀·t)
    → ω₀가 크면 반응이 매우 빨라서(λ = 2cω₀) dt = 1/60로는 어떤 방법도 틀린다.
      낙엽에 부분 스텝(1/60초를 10번)을 쓴 근거다.

비교하는 방법: Euler, semi-implicit Euler, midpoint(강의의 modified Euler, 2차 Runge–Kutta), RK4.
Velocity Verlet는 가속도가 위치에만 의존한다고 가정해서 속도에 따라 달라지는 항력에는 그대로 쓸 수
없으므로 넣지 않았다.
결과는 experiments/results/integrators.md에 저장한다.
"""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402

G = config.GRAVITY
AREA = config.LEAF_LENGTH * config.LEAF_WIDTH
K = config.AIR_DENSITY * config.LEAF_DRAG_NORMAL * AREA / (2.0 * config.LEAF_MASS)
V_T = math.sqrt(G / K)
INERTIA = config.LEAF_MASS * config.LEAF_LENGTH ** 2 / 12.0
C_SPIN = (config.AIR_DENSITY * config.LEAF_DRAG_NORMAL * AREA * (config.LEAF_LENGTH / 2.0) ** 3
          / (2.0 * INERTIA))


# ---------------------------------------------------------------- 문제 A: 낙하
def fall_accel(v: float) -> float:
    return G - K * v * v


def fall_exact(t: float) -> tuple[float, float]:
    x = G * t / V_T
    return V_T ** 2 / G * math.log(math.cosh(x)), V_T * math.tanh(x)


def step_euler(y, v, dt):
    return y + v * dt, v + fall_accel(v) * dt            # 위치를 옛 속도로


def step_semi_implicit(y, v, dt):
    v_new = v + fall_accel(v) * dt                        # 속도 먼저
    return y + v_new * dt, v_new                          # 새 속도로 위치


def step_midpoint(y, v, dt):
    v_half = v + fall_accel(v) * dt / 2.0                 # 반 걸음 가 보고
    return y + v_half * dt, v + fall_accel(v_half) * dt   # 거기 기울기로 한 걸음


def step_rk4(y, v, dt):
    k1y, k1v = v, fall_accel(v)
    k2y, k2v = v + k1v * dt / 2, fall_accel(v + k1v * dt / 2)
    k3y, k3v = v + k2v * dt / 2, fall_accel(v + k2v * dt / 2)
    k4y, k4v = v + k3v * dt, fall_accel(v + k3v * dt)
    return (y + dt / 6 * (k1y + 2 * k2y + 2 * k3y + k4y),
            v + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v))


METHODS = {
    "Euler": step_euler,
    "semi-implicit Euler": step_semi_implicit,
    "midpoint (RK2)": step_midpoint,
    "RK4": step_rk4,
}


def fall_errors(step, dt: float, duration: float = 1.0) -> tuple[float, float]:
    """0~duration초 동안 위치·속도의 최대 오차."""
    y = v = 0.0
    worst_y = worst_v = 0.0
    for n in range(1, round(duration / dt) + 1):
        y, v = step(y, v, dt)
        ey, ev = fall_exact(n * dt)
        if not (math.isfinite(y) and math.isfinite(v)):
            return math.inf, math.inf
        worst_y, worst_v = max(worst_y, abs(y - ey)), max(worst_v, abs(v - ev))
    return worst_y, worst_v


# ---------------------------------------------------------------- 문제 B: 회전 감쇠
def spin_rate(w: float) -> float:
    return -C_SPIN * w * abs(w)


def spin_step(name: str, w: float, dt: float) -> float:
    if name in ("Euler", "semi-implicit Euler"):          # 회전만 보면 두 방법이 같다
        return w + spin_rate(w) * dt
    if name == "midpoint (RK2)":
        return w + spin_rate(w + spin_rate(w) * dt / 2) * dt
    k1 = spin_rate(w)
    k2 = spin_rate(w + k1 * dt / 2)
    k3 = spin_rate(w + k2 * dt / 2)
    k4 = spin_rate(w + k3 * dt)
    return w + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def spin_run(name: str, w0: float, dt: float, duration: float = 0.5):
    """반환: (최대 오차, 첫 스텝 값, 정확한 첫 스텝 값, 부호가 뒤집힌 횟수)"""
    w = w0
    worst = 0.0
    flips = 0
    first = None
    for n in range(1, round(duration / dt) + 1):
        new = spin_step(name, w, dt)
        if not math.isfinite(new):
            return math.inf, first, None, flips
        if new * w < 0:
            flips += 1
        w = new
        if first is None:
            first = w
        worst = max(worst, abs(w - w0 / (1 + C_SPIN * w0 * n * dt)))
    return worst, first, w0 / (1 + C_SPIN * w0 * dt), flips


# ---------------------------------------------------------------- 출력
def fmt(x: float) -> str:
    if not math.isfinite(x):
        return "발산"
    return f"{x:.2e}"


def main() -> None:
    lines = ["# 적분기 비교 실험", "",
             f"낙엽 값: m = {config.LEAF_MASS} kg, L = {config.LEAF_LENGTH} m, 넓이 A = {AREA:.4f} m², "
             f"C_n = {config.LEAF_DRAG_NORMAL}, ρ = {config.AIR_DENSITY}",
             f"종단속도 V_t = {V_T:.4f} m/s, 회전 감쇠 계수 c = {C_SPIN:.4f}", ""]

    # 문제 A
    dts = [1 / 15, 1 / 30, 1 / 60, 1 / 120, 1 / 240]
    lines += ["## 문제 A. 낙하 (0~1초 최대 오차)", "",
              "### 속도 오차 [m/s]", "",
              "| 방법 | " + " | ".join(f"dt = 1/{round(1 / dt)}" for dt in dts) + " | 오차 비율 (dt 절반마다) | 차수 |",
              "|---|" + "---|" * (len(dts) + 2)]
    errors = {}
    for name, step in METHODS.items():
        errors[name] = [fall_errors(step, dt) for dt in dts]
    for which, label in ((1, "속도"), (0, "위치")):
        if which == 0:
            lines += ["", "### 위치 오차 [m]", "",
                      "| 방법 | " + " | ".join(f"dt = 1/{round(1 / dt)}" for dt in dts)
                      + " | 오차 비율 (dt 절반마다) | 차수 |",
                      "|---|" + "---|" * (len(dts) + 2)]
        for name in METHODS:
            values = [e[which] for e in errors[name]]
            ratios = [values[i] / values[i + 1] for i in range(len(values) - 1)
                      if math.isfinite(values[i]) and values[i + 1] > 0]
            ratio = ratios[-1] if ratios else math.nan
            order = math.log2(ratio) if ratio > 0 else math.nan
            lines.append(f"| {name} | " + " | ".join(fmt(x) for x in values)
                         + f" | {ratio:.1f} | {order:.2f} |")
            print(f"[A {label}] {name}: " + ", ".join(fmt(x) for x in values) + f"  order≈{order:.2f}")

    big = [0.1, 0.15, 0.2]
    lines += ["", "### 큰 dt에서 (속도 최대 오차 [m/s], 선형화한 안정 한계 dt < 2/λ = "
              f"{2 / (2 * K * V_T):.3f} s)", "",
              "| 방법 | " + " | ".join(f"dt = {dt}" for dt in big) + " |", "|---|" + "---|" * len(big)]
    for name, step in METHODS.items():
        values = [fall_errors(step, dt, duration=3.0)[1] for dt in big]
        lines.append(f"| {name} | " + " | ".join(fmt(x) for x in values) + " |")

    # 문제 B
    w0 = config.LEAF_MAX_ANGULAR_SPEED
    lam = 2 * C_SPIN * w0
    lines += ["", f"## 문제 B. 회전 감쇠 (ω₀ = {w0:g} rad/s, 처음 반응 빠르기 λ = 2cω₀ = {lam:.0f} /s)", "",
              "| 방법 | dt | λ·dt | 첫 스텝 값 (정확: 아래) | 0~0.5초 최대 오차 [rad/s] | 회전 방향이 뒤집힌 횟수 |",
              "|---|---|---|---|---|---|"]
    for dt, label in ((1 / 60, "1/60"), (1 / 600, "1/600 (부분 스텝 10번)")):
        for name in ("Euler", "midpoint (RK2)", "RK4"):
            worst, first, exact_first, flips = spin_run(name, w0, dt)
            first_text = f"{first:.1f} ({exact_first:.1f})" if first is not None else "-"
            shown = "Euler = semi-implicit" if name == "Euler" else name
            lines.append(f"| {shown} | {label} | {lam * dt:.2f} | {first_text} | {fmt(worst)} | {flips} |")
            print(f"[B] {name} dt={label}: first={first_text} worst={fmt(worst)} flips={flips}")

    out = ROOT / "experiments" / "results" / "integrators.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
