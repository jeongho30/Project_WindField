"""장애물: 왼쪽과 오른쪽 화면이 함께 쓰는 고체 영역.

격자 칸 단위의 고체 마스크(칸마다 True/False)로 표현한다.
- 격자 바람은 이 마스크를 경계 조건으로 쓴다 (바람이 돌아감).
- 기본 바람은 무시한다 (바람이 통과함).
- 낙엽은 양쪽 화면 모두에서 부딪힌다.

고체에는 두 종류가 있다.
- 정지 장애물: 장면 프리셋 + 마우스로 칠한 칸. 속도 0
- 끄는 장애물: 마우스로 잡아 옮기는 직사각형. 움직이는 속도를 '고체 속도'로 격자에 칠해서,
  격자 바람에서는 주변 공기를 밀어낸다.
"""

import itertools
import math
from dataclasses import dataclass

import numpy as np

import config

# 모든 Obstacles 객체가 함께 쓰는 버전 번호. 새 객체를 만들어도 번호가 겹치지 않아서
# 계산·그리기 캐시가 예전 장애물 모양을 다시 쓰는 일이 없다.
_VERSION_COUNTER = itertools.count(1)


@dataclass(frozen=True)
class Rect:
    """직사각형 [m]. x0 <= x <= x1, y0 <= y <= y1"""
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass(frozen=True)
class Preset:
    name: str
    rects: tuple[Rect, ...]
    probe: Rect | None  # 바람 그늘을 재는 영역 (장애물 뒤쪽)


# 키 번호 -> 장면. 높이는 땅(y = 0)에서부터 잰다.
PRESETS: dict[str, Preset] = {
    "0": Preset("장애물 없음", (), None),
    "1": Preset("벽 하나",
                (Rect(2.0, 0.0, 2.3, 2.6),),
                Rect(2.5, 0.2, 3.7, 2.2)),
    "2": Preset("떠 있는 상자",
                (Rect(1.9, 2.9, 2.5, 3.5),),
                Rect(2.8, 2.9, 4.0, 3.5)),
    "3": Preset("틈 있는 벽",
                (Rect(2.0, 0.0, 2.3, 1.7), Rect(2.0, 2.5, 2.3, config.WORLD_SIZE)),
                Rect(2.5, 0.2, 3.7, 1.4)),
}


class Mover:
    """마우스로 끄는 직사각형 장애물. 위치는 왼쪽 아래 모서리 [m]."""

    def __init__(self, x: float, y: float, width: float, height: float) -> None:
        self.x, self.y = x, y
        self.width, self.height = width, height
        self.vx = self.vy = 0.0
        self.target: tuple[float, float] | None = None  # 끌고 있을 때 목표 위치

    @property
    def rect(self) -> Rect:
        return Rect(self.x, self.y, self.x + self.width, self.y + self.height)

    def contains(self, x: float, y: float) -> bool:
        r = self.rect
        return r.x0 <= x <= r.x1 and r.y0 <= y <= r.y1

    def update(self, dt: float) -> None:
        """목표 위치를 부드럽게 따라간다. 움직인 거리 / dt 가 이 장애물의 속도다."""
        if self.target is None:
            self.vx = self.vy = 0.0
            return
        tx = min(max(self.target[0], 0.0), config.WORLD_SIZE - self.width)
        ty = min(max(self.target[1], 0.0), config.WORLD_SIZE - self.height)
        blend = 1.0 - math.exp(-dt * config.MOVER_FOLLOW_RATE)
        dx, dy = (tx - self.x) * blend, (ty - self.y) * blend
        distance = math.hypot(dx, dy)
        limit = config.MOVER_MAX_SPEED * dt
        if distance > limit:
            dx, dy = dx * limit / distance, dy * limit / distance
        self.x += dx
        self.y += dy
        self.vx, self.vy = dx / dt, dy / dt


class Obstacles:
    def __init__(self, n: int = config.GRID_N) -> None:
        self.n = n
        self.h = config.WORLD_SIZE / n
        self.static = np.zeros((n, n), dtype=bool)   # 정지 장애물 (프리셋 + 칠한 칸)
        self.mover = Mover(*config.MOVER_START, *config.MOVER_SIZE)
        self.mover_enabled = True                    # M 키로 끄는 장애물을 숨기거나 보인다
        self._mover_mask = self._cells_in_rect(self.mover.rect)

        self.solid = np.zeros((n, n), dtype=bool)          # 모든 고체 칸
        self.solid_velocity = np.zeros((2, n, n))           # 고체 칸이 움직이는 속도 [m/s]

        self.preset_key = "0"
        self.probe: Rect | None = None
        self.probe_points = np.zeros((0, 2))
        self.static_version = next(_VERSION_COUNTER)  # 정지 장애물이 바뀔 때마다 새 번호
        self.version = 0                              # 고체 모양 전체가 바뀔 때마다 새 번호
        self._rebuild()

        centers = (np.arange(n) + 0.5) * self.h
        self._centers_x, self._centers_y = np.meshgrid(centers, centers, indexing="ij")

    @property
    def preset_name(self) -> str:
        return PRESETS[self.preset_key].name

    # ------------------------------------------------------------ 바꾸기
    def load_preset(self, key: str) -> None:
        preset = PRESETS[key]
        self.preset_key = key
        self.static[:] = False
        for rect in preset.rects:
            self.static |= self._cells_in_rect(rect)
        self.probe = preset.probe
        self.probe_points = self._probe_points(preset.probe)
        self.static_version = next(_VERSION_COUNTER)
        self._rebuild()

    def paint(self, points: np.ndarray, value: bool) -> None:
        """붓 자국(위치들 (M, 2))이 지나간 칸을 정지 장애물로 칠하거나(value=True) 지운다."""
        if len(points) == 0:
            return
        brush = np.zeros_like(self.static)
        for x, y in points:
            brush |= (self._centers_x - x) ** 2 + (self._centers_y - y) ** 2 <= config.BRUSH_RADIUS ** 2
        new_static = self.static | brush if value else self.static & ~brush
        if np.array_equal(new_static, self.static):
            return
        self.static = new_static
        self.static_version = next(_VERSION_COUNTER)
        self._rebuild()

    def set_mover_enabled(self, enabled: bool) -> None:
        self.mover_enabled = enabled
        self.mover.target = None

    def update(self, dt: float) -> None:
        """물리 스텝마다: 끄는 장애물을 옮기고 고체 마스크와 고체 속도를 맞춘다."""
        self.mover.update(dt)
        if self.mover_enabled:
            mask = self._cells_in_rect(self.mover.rect)
        else:
            mask = np.zeros_like(self.static)
        if not np.array_equal(mask, self._mover_mask):
            self._mover_mask = mask
            self._rebuild()
        self.solid_velocity[:] = 0.0
        self.solid_velocity[0][mask] = self.mover.vx
        self.solid_velocity[1][mask] = self.mover.vy

    # ------------------------------------------------------------ 묻기
    def solid_at(self, positions: np.ndarray) -> np.ndarray:
        """위치들(N, 2)이 고체 칸 안인지."""
        index = np.clip(np.floor(positions / self.h).astype(np.intp), 0, self.n - 1)
        return self.solid[index[:, 0], index[:, 1]]

    # ------------------------------------------------------------ 내부
    def _rebuild(self) -> None:
        self.solid = self.static | self._mover_mask
        self.version = next(_VERSION_COUNTER)

    def _cells_in_rect(self, rect: Rect) -> np.ndarray:
        """칸 중심이 직사각형 안에 들어오는 칸."""
        centers = (np.arange(self.n) + 0.5) * self.h
        in_x = (centers >= rect.x0) & (centers <= rect.x1)
        in_y = (centers >= rect.y0) & (centers <= rect.y1)
        return in_x[:, None] & in_y[None, :]

    @staticmethod
    def _probe_points(probe: Rect | None) -> np.ndarray:
        if probe is None:
            return np.zeros((0, 2))
        count = config.PROBE_SAMPLES
        xs = np.linspace(probe.x0, probe.x1, count)
        ys = np.linspace(probe.y0, probe.y1, count)
        grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
        return np.column_stack([grid_x.ravel(), grid_y.ravel()])
