"""화면 하나의 시뮬레이션 묶음: 바람 모델 하나 + 그 바람 속의 물체들.

왼쪽과 오른쪽 화면은 바람 모델만 다르다. 물체는 같은 난수 시드로 만들어서
똑같은 상태에서 출발하므로, 움직임의 차이는 바람 모델의 차이에서만 생긴다.
"""

from typing import Protocol

import numpy as np

import config
from bodies import DustParticles


class WindModel(Protocol):
    """두 바람 모델(기본, 격자)이 똑같이 제공하는 기능. 물체는 이것만 알면 된다."""

    name: str

    def step(self, dt: float) -> None: ...

    def velocity_at(self, positions: np.ndarray) -> np.ndarray: ...


class Scene:
    def __init__(self, wind: WindModel, seed: int, title: str | None = None) -> None:
        self.wind = wind
        self.title = title or wind.name
        self.dust = DustParticles(config.DUST_COUNT, np.random.default_rng(seed))

    def step(self, dt: float) -> None:
        self.wind.step(dt)
        self.dust.step(dt, self.wind)
