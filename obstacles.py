"""장애물: 왼쪽과 오른쪽 화면이 함께 쓰는 고체 영역.

격자 칸 단위의 고체 마스크(칸마다 True/False)로 표현한다.
- 격자 바람은 이 마스크를 경계 조건으로 쓴다 (바람이 돌아감).
- 기본 바람은 무시한다 (바람이 통과함).

고체 칸마다 '고체 속도'도 가진다. 지금은 모두 0이고,
3일차에 마우스로 끄는 장애물, 4일차에 경첩 판이 이 값을 채운다.
"""

import itertools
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


class Obstacles:
    def __init__(self, n: int = config.GRID_N) -> None:
        self.n = n
        self.h = config.WORLD_SIZE / n
        self.static = np.zeros((n, n), dtype=bool)
        self.solid_velocity = np.zeros((2, n, n))  # 고체 칸이 움직이는 속도 [m/s]
        self.preset_key = "0"
        self.probe: Rect | None = None
        self.probe_points = np.zeros((0, 2))
        self.version = next(_VERSION_COUNTER)  # 모양이 바뀔 때마다 새 번호 (캐시 갱신용)

    @property
    def solid(self) -> np.ndarray:
        return self.static

    @property
    def preset_name(self) -> str:
        return PRESETS[self.preset_key].name

    def load_preset(self, key: str) -> None:
        preset = PRESETS[key]
        self.preset_key = key
        self.static[:] = False
        for rect in preset.rects:
            self._fill_rect(rect)
        self.probe = preset.probe
        self.probe_points = self._probe_points(preset.probe)
        self.version = next(_VERSION_COUNTER)

    def solid_at(self, positions: np.ndarray) -> np.ndarray:
        """위치들(N, 2)이 고체 칸 안인지."""
        index = np.clip(np.floor(positions / self.h).astype(np.intp), 0, self.n - 1)
        return self.solid[index[:, 0], index[:, 1]]

    def _fill_rect(self, rect: Rect) -> None:
        """칸 중심이 직사각형 안에 들어오는 칸을 고체로 만든다."""
        centers = (np.arange(self.n) + 0.5) * self.h
        in_x = (centers >= rect.x0) & (centers <= rect.x1)
        in_y = (centers >= rect.y0) & (centers <= rect.y1)
        self.static |= in_x[:, None] & in_y[None, :]

    @staticmethod
    def _probe_points(probe: Rect | None) -> np.ndarray:
        if probe is None:
            return np.zeros((0, 2))
        count = config.PROBE_SAMPLES
        xs = np.linspace(probe.x0, probe.x1, count)
        ys = np.linspace(probe.y0, probe.y1, count)
        grid_x, grid_y = np.meshgrid(xs, ys, indexing="ij")
        return np.column_stack([grid_x.ravel(), grid_y.ravel()])
