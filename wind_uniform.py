"""기본 바람 모델 (왼쪽 화면).

공간 전체에 같은 바람이 분다. 장애물이 있어도 그대로 통과한다.
게임에서 흔히 쓰는 '전역 바람'이며, 이 프로젝트가 개선하려는 대상이다.

바람 모델 공통 기능 (격자 바람도 똑같이 제공한다)
- step(dt): 한 스텝 진행
- velocity_at(positions): 위치들의 바람 속도
"""

import numpy as np

from gust import Gust


class UniformWind:
    name = "기본 바람 (균일)"

    def __init__(self, gust: Gust) -> None:
        self.gust = gust

    def step(self, dt: float) -> None:
        # 이 모델은 따로 가진 상태가 없다. 돌풍 신호는 main 루프에서 진행시킨다.
        pass

    def velocity_at(self, positions: np.ndarray) -> np.ndarray:
        """positions: (N, 2) 위치 [m] -> (N, 2) 바람 속도 [m/s]. 위치와 상관없이 모두 같다."""
        velocity = np.zeros_like(positions, dtype=float)
        velocity[:, 0] = self.gust.speed
        return velocity
