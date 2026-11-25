"""격자 연산 모음. 축 개수와 무관하게 작성해서 2D와 3D 격자 모두에 쓸 수 있다.

격자 배치: 엇갈린 격자 (MAC grid)
- 압력, 연기 같은 스칼라는 칸 중심에 저장한다. 배열 모양 = 칸 수 (nx, ny[, nz])
- 속도 성분 k는 축 k에 수직인 칸 경계면(면)의 중심에 저장한다.
  그래서 축 k 방향으로 배열이 하나 더 길다. 2D 예: u_x는 (nx + 1, ny), u_y는 (nx, ny + 1)
- 발산은 칸의 양쪽 면 속도 차이, 압력 기울기는 면의 양쪽 칸 압력 차이로 바로 계산된다.
  칸 중심에 속도를 모두 저장하면 두 계산의 위치가 어긋나서 투영 뒤에도 발산이 남고
  체커보드 모양 오차가 생긴다.

배열의 첫 번째 축이 x, 두 번째 축이 y, (세 번째 축이 z)이다.
위치는 미터 단위이며, 격자 한 칸의 크기는 h이다.
"""

import itertools

import numpy as np


# ---------------------------------------------------------------- 격자점 위치
def cell_offset(dim: int) -> tuple[float, ...]:
    """칸 중심 값의 위치 오프셋 (칸 단위)."""
    return (0.5,) * dim


def face_offset(dim: int, axis: int) -> tuple[float, ...]:
    """축 axis에 수직인 면 값의 위치 오프셋. 그 축 방향으로는 칸 경계(0)에 있다."""
    return tuple(0.0 if k == axis else 0.5 for k in range(dim))


def face_shape(cell_shape: tuple[int, ...], axis: int) -> tuple[int, ...]:
    shape = list(cell_shape)
    shape[axis] += 1
    return tuple(shape)


def sample_points(shape: tuple[int, ...], offset: tuple[float, ...], h: float) -> np.ndarray:
    """모양이 shape이고 오프셋이 offset인 격자 배열의 각 값이 놓인 실제 위치 (M, D) [m]."""
    axes = [(np.arange(n) + off) * h for n, off in zip(shape, offset)]
    mesh = np.meshgrid(*axes, indexing="ij")
    return np.stack([m.ravel() for m in mesh], axis=1)


def axis_slice(dim: int, axis: int, index) -> tuple:
    """축 axis에서 index 위치만 고르는 슬라이스. 예) 2D에서 axis=0, index=0 -> [0, :]"""
    return tuple(index if k == axis else slice(None) for k in range(dim))


# ---------------------------------------------------------------- 보간
def interpolate(field: np.ndarray, offset: tuple[float, ...], positions: np.ndarray,
                h: float) -> np.ndarray:
    """격자 값 field를 임의 위치들(M, D)에서 선형 보간한다 (2D는 쌍선형, 3D는 삼선형).

    격자 밖의 위치는 가장 가까운 가장자리 값으로 잘라서 쓴다.
    """
    dim = field.ndim
    shape = np.array(field.shape)
    grid_pos = positions / h - np.asarray(offset)            # 칸 단위 좌표
    grid_pos = np.clip(grid_pos, 0.0, shape - 1)
    base = np.minimum(np.floor(grid_pos).astype(np.intp), shape - 2)
    frac = grid_pos - base                                   # 0~1 사이 비율

    result = np.zeros(len(positions))
    # 둘러싼 2^D개 꼭짓점 값에 거리 비율로 가중치를 주어 더한다.
    for corner in itertools.product((0, 1), repeat=dim):
        weight = np.ones(len(positions))
        index = []
        for k, c in enumerate(corner):
            weight *= frac[:, k] if c else 1.0 - frac[:, k]
            index.append(base[:, k] + c)
        result += weight * field[tuple(index)]
    return result


# ---------------------------------------------------------------- 미분 연산 (수학 04)
def divergence(faces: list[np.ndarray], h: float) -> np.ndarray:
    """발산: 각 칸에서 빠져나가는 양. div = Σ_k (u_k[i+1] - u_k[i]) / h"""
    return sum(np.diff(f, axis=k) for k, f in enumerate(faces)) / h


def face_gradient(phi: np.ndarray, axis: int, h: float) -> np.ndarray:
    """칸 중심 스칼라 phi의 기울기를 축 axis의 면에서 계산한다.

    격자 밖은 phi = 0으로 둔다. 바람이 빠져나가는 경계(압력 0)에서 이 값이 그대로 쓰이고,
    다른 경계 면은 호출하는 쪽에서 '닫힌 면'으로 걸러낸다.
    """
    pad = [(0, 0)] * phi.ndim
    pad[axis] = (1, 1)
    return np.diff(np.pad(phi, pad), axis=axis) / h
