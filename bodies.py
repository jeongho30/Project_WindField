"""시뮬레이션 속 물체들.

- 먼지 입자 (1일차)
- 낙엽, 경첩 판 (이후 추가)
"""

import math

import numpy as np

import config


class DustParticles:
    """먼지 입자: 질량이 거의 없어 바람을 거의 그대로 따라가는 점들.

    흐름을 눈으로 보여주는 추적 입자 역할을 한다.
    입자가 많으므로 위치와 속도를 (N, 2) numpy 배열로 묶어 한 번에 계산한다.
    """

    def __init__(self, count: int, rng: np.random.Generator) -> None:
        self._rng = rng
        self.pos = rng.uniform(0.0, config.WORLD_SIZE, (count, 2))  # 위치 [m]
        self.vel = np.zeros((count, 2))                              # 속도 [m/s]

    def step(self, dt: float, wind) -> None:
        wind_velocity = wind.velocity_at(self.pos)

        # 입자 속도가 바람 속도로 다가가는 1차 응답: dv/dt = (u - v) / tau
        # 명시적 Euler(v += (u - v) * dt / tau)는 dt > 2*tau이면 값이 발산한다.
        # 한 스텝 동안 바람이 일정하다고 보고 정확히 푼 해(지수 감쇠)를 쓰면
        # dt와 tau 값에 상관없이 안정적이다.
        blend = 1.0 - math.exp(-dt / config.DUST_RESPONSE_TIME)
        self.vel += (wind_velocity - self.vel) * blend

        # 속도를 먼저 갱신하고, 새 속도로 위치를 옮긴다 (semi-implicit Euler).
        self.pos += self.vel * dt

        self._respawn_lost(wind)

    def _respawn_lost(self, wind) -> None:
        """화면 밖으로 나갔거나 바람이 없는 곳(고체 안)에 들어간 입자를
        왼쪽 끝(바람이 들어오는 쪽)에서 다시 출발시킨다.

        먼지는 바람을 보여주는 추적 입자라서, 바람이 갈 수 없는 곳에는 머물지 않는다.
        기본 바람은 장애물을 모르므로 왼쪽 화면의 먼지는 벽을 그대로 통과한다.

        같은 스텝에 다시 들어온 입자들을 모두 x = 0에 두면, 균일한 바람에서는
        영원히 같은 x로 함께 움직여 세로줄 무늬가 생긴다. 그래서 격자 한 칸 폭
        안에서 x를 무작위로 흩어 놓는다.
        """
        size = config.WORLD_SIZE
        outside = ((self.pos < 0.0) | (self.pos > size)).any(axis=1)
        lost = outside | wind.is_blocked(np.clip(self.pos, 0.0, size))
        count = int(lost.sum())
        if count == 0:
            return
        cell = size / config.GRID_N
        self.pos[lost, 0] = self._rng.uniform(0.0, cell, count)
        self.pos[lost, 1] = self._rng.uniform(0.0, size, count)
        self.vel[lost] = 0.0
