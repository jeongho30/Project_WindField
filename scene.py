"""화면 하나의 시뮬레이션 묶음: 바람 모델 하나 + 그 바람 속의 물체들.

왼쪽과 오른쪽 화면은 바람 모델만 다르다. 장애물은 두 화면이 같은 것을 공유하고,
물체는 같은 난수 시드와 같은 뿌리기 값으로 만들어서 똑같은 상태에서 출발한다.
그래서 두 화면의 차이는 바람 모델의 차이에서만 생긴다.
"""

from typing import Protocol

import numpy as np

import config
from bodies import DustParticles, Leaves
from gust import Gust
from obstacles import Obstacles


class WindModel(Protocol):
    """두 바람 모델(기본, 격자)이 똑같이 제공하는 기능. 물체는 이것만 알면 된다."""

    name: str
    gust: Gust
    smoke: np.ndarray
    vorticity: np.ndarray

    def step(self, dt: float) -> None: ...

    def velocity_at(self, positions: np.ndarray) -> np.ndarray: ...

    def is_blocked(self, positions: np.ndarray) -> np.ndarray: ...


class Scene:
    def __init__(self, wind: WindModel, obstacles: Obstacles, seed: int,
                 title: str | None = None) -> None:
        self.wind = wind
        self.obstacles = obstacles
        self.title = title or wind.name
        self.dust = DustParticles(config.DUST_COUNT, np.random.default_rng(seed))
        self.leaves = Leaves()

    def step(self, dt: float) -> None:
        self.wind.step(dt)
        self.dust.step(dt, self.wind)
        self.leaves.step(dt, self.wind, self.obstacles)

    def shadow_ratio(self) -> float | None:
        """장애물 뒤 측정 영역의 평균 풍속(x 방향) / 지금 들어오는 바람 세기.

        1이면 장애물이 바람을 전혀 막지 못한 것이고, 0에 가까울수록 바람 그늘이 짙다.
        """
        points = self.obstacles.probe_points
        speed = self.wind.gust.speed
        if len(points) == 0 or speed < 0.05:
            return None
        return float(self.wind.velocity_at(points)[:, 0].mean() / speed)

    def mean_spin(self) -> float | None:
        """공중에 떠 있는 낙엽(아무것에도 닿지 않은 낙엽)의 평균 회전 빠르기 |각속도| [rad/s].

        부딪혀서 생긴 회전은 빼고, 바람 때문에 생긴 회전만 보려는 값이다.
        """
        airborne = ~self.leaves.touching
        if not airborne.any():
            return None
        return float(np.abs(self.leaves.omega[airborne]).mean())
