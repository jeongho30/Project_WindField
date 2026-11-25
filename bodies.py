"""시뮬레이션 속 물체들.

- 먼지 입자: 바람을 거의 그대로 따라가는 추적 입자
- 낙엽: 회전하는 얇은 판 (물리 계산은 leaf_physics.py)
- 경첩 판 (4일차 추가 예정)
"""

import math

import numpy as np

import config
import leaf_physics


class Leaves:
    """낙엽 여러 장. 상태를 배열로 묶어 두고 계산은 leaf_physics.step에 맡긴다."""

    INERTIA = config.LEAF_MASS * config.LEAF_LENGTH ** 2 / 12.0  # 얇은 막대의 관성모멘트
    PARAMS = (
        config.LEAF_MASS, INERTIA, config.LEAF_LENGTH / 2.0,
        config.LEAF_LENGTH * config.LEAF_WIDTH / 2.0,   # 끝점 하나가 맡는 넓이 (판의 절반)
        config.AIR_DENSITY, config.LEAF_DRAG_NORMAL, config.LEAF_DRAG_TANGENT, config.GRAVITY,
        config.LEAF_RESTITUTION, config.LEAF_FRICTION, config.LEAF_MAX_RELATIVE_SPEED,
        config.LEAF_MAX_ANGULAR_SPEED, config.WORLD_SIZE,
    )

    def __init__(self) -> None:
        self.pos = np.zeros((0, 2))      # 중심 위치 [m]
        self.vel = np.zeros((0, 2))      # 중심 속도 [m/s]
        self.angle = np.zeros(0)         # 판의 각도 [rad] (x축에서 반시계 방향)
        self.omega = np.zeros(0)         # 각속도 [rad/s]
        self.touching = np.zeros(0, dtype=bool)  # 지난 스텝에 땅이나 고체에 닿았는지
        self.color = np.zeros(0, dtype=int)

    @property
    def count(self) -> int:
        return len(self.pos)

    def spawn(self, pos: np.ndarray, angle: np.ndarray, omega: np.ndarray,
              color: np.ndarray) -> None:
        self.pos = np.concatenate([self.pos, pos])
        self.vel = np.concatenate([self.vel, np.zeros_like(pos)])
        self.angle = np.concatenate([self.angle, angle])
        self.omega = np.concatenate([self.omega, omega])
        self.touching = np.concatenate([self.touching, np.zeros(len(pos), dtype=bool)])
        self.color = np.concatenate([self.color, color])
        # 너무 많아지면 오래된 것부터 지운다.
        extra = self.count - config.LEAF_MAX_COUNT
        if extra > 0:
            self._keep(np.arange(self.count) >= extra)

    def endpoints(self) -> np.ndarray:
        """(N, 2, 2): 각 낙엽의 앞 끝점(+L/2)과 뒤 끝점(-L/2) 위치."""
        half = config.LEAF_LENGTH / 2.0
        direction = np.column_stack([np.cos(self.angle), np.sin(self.angle)]) * half
        return np.stack([self.pos + direction, self.pos - direction], axis=1)

    def step(self, dt: float, wind, obstacles) -> None:
        if self.count == 0:
            return
        wind_ends = wind.velocity_at(self.endpoints().reshape(-1, 2)).reshape(-1, 2, 2)
        leaf_physics.step(self.pos, self.vel, self.angle, self.omega, self.touching, wind_ends,
                          dt, config.LEAF_SUBSTEPS, obstacles.solid, obstacles.solid_velocity,
                          obstacles.h, self.PARAMS)
        # 화면 옆이나 위로 날아간 낙엽은 지운다.
        size = config.WORLD_SIZE
        x, y = self.pos[:, 0], self.pos[:, 1]
        self._keep((x > -0.2) & (x < size + 0.2) & (y < size + 0.5))

    def _keep(self, mask: np.ndarray) -> None:
        self.pos, self.vel = self.pos[mask], self.vel[mask]
        self.angle, self.omega, self.color = self.angle[mask], self.omega[mask], self.color[mask]
        self.touching = self.touching[mask]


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
