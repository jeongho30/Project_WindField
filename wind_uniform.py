"""기본 바람 모델 (왼쪽 화면).

공간 전체에 같은 바람이 분다. 장애물이 있어도 그대로 통과한다.
게임에서 흔히 쓰는 '전역 바람'이며, 이 프로젝트가 개선하려는 대상이다.

바람 모델 공통 기능 (격자 바람도 똑같이 제공한다)
- step(dt): 한 스텝 진행
- velocity_at(positions): 위치들의 바람 속도
- is_blocked(positions): 그 위치에 바람이 없는지 (고체 안인지)
- smoke: 화면에 그릴 연기 농도 격자
- vorticity: 화면에 그릴 회전(curl) 격자
"""

import numpy as np

import config
from gust import Gust, smoke_profile


class UniformWind:
    name = "기본 바람 (균일)"

    def __init__(self, gust: Gust) -> None:
        self.gust = gust
        # 균일한 바람에서는 들어온 연기 띠가 휘지 않고 그대로 가로지른다 (벽도 통과).
        self.smoke = np.tile(smoke_profile(config.GRID_N), (config.GRID_N, 1))
        # 어디서나 같은 바람은 회전(curl)이 0이다. 소용돌이가 생길 수 없다.
        self.vorticity = np.zeros((config.GRID_N, config.GRID_N))

    def step(self, dt: float) -> None:
        # 이 모델은 따로 가진 상태가 없다. 돌풍 신호는 main 루프에서 진행시킨다.
        pass

    def velocity_at(self, positions: np.ndarray) -> np.ndarray:
        """positions: (N, 2) 위치 [m] -> (N, 2) 바람 속도 [m/s]. 위치와 상관없이 모두 같다."""
        velocity = np.zeros_like(positions, dtype=float)
        velocity[:, 0] = self.gust.speed
        return velocity

    def is_blocked(self, positions: np.ndarray) -> np.ndarray:
        """이 모델의 바람에게 장애물은 없다."""
        return np.zeros(len(positions), dtype=bool)
