"""돌풍 신호: 시간에 따라 변하는 바람 세기.

왼쪽 화면(기본 바람)과 오른쪽 화면(격자 바람의 유입 경계)이 같은 신호를 써야
두 화면을 공정하게 비교할 수 있다. 그래서 바람 모델과 따로 두고,
main 루프에서 물리 스텝마다 한 번만 진행시킨다.
"""

import math

import numpy as np

import config


class Gust:
    """바람 세기 = 기본 세기 x (1 + 사인파들의 합 + 무작위 변화)."""

    def __init__(self, base_speed: float, rng: np.random.Generator) -> None:
        self.base_speed = base_speed
        self.time = 0.0
        self.speed = base_speed  # 지금 이 순간의 바람 세기 [m/s]

        self._rng = rng
        self._noise = 0.0
        # 사인파마다 시작 위상을 다르게 해서 규칙적인 반복처럼 보이지 않게 한다.
        self._phases = rng.uniform(0.0, 2.0 * math.pi, len(config.GUST_WAVES))

    def step(self, dt: float) -> None:
        self.time += dt

        # 부드러운 무작위 변화: 0을 중심으로 천천히 흔들리는 값
        # (Ornstein-Uhlenbeck 과정). 정확한 이산화 공식을 써서 dt가 바뀌어도
        # 흔들림의 크기(표준편차 1)와 시간 척도(tau)가 유지된다.
        decay = math.exp(-dt / config.GUST_NOISE_TAU)
        spread = math.sqrt(1.0 - decay * decay)
        self._noise = self._noise * decay + spread * self._rng.standard_normal()

        factor = 1.0 + config.GUST_NOISE_STRENGTH * self._noise
        for (amplitude, frequency), phase in zip(config.GUST_WAVES, self._phases):
            factor += amplitude * math.sin(2.0 * math.pi * frequency * self.time + phase)

        # 바람이 거꾸로 불지는 않게 0 아래로는 자른다.
        self.speed = max(0.0, self.base_speed * factor)

    def change_base_speed(self, delta: float) -> None:
        self.base_speed = min(config.WIND_SPEED_MAX, max(0.0, self.base_speed + delta))


def smoke_profile(n: int) -> np.ndarray:
    """왼쪽 끝(바람이 들어오는 쪽)에서 들어오는 연기의 높이별 농도 (길이 n, 0 또는 1).

    두 화면이 같은 모양을 써야 연기 비교가 공정하다.
    """
    heights = (np.arange(n) + 0.5) * config.WORLD_SIZE / n
    return ((heights % config.SMOKE_BAND_SPACING) < config.SMOKE_BAND_WIDTH).astype(float)
