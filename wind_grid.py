"""격자 바람 모델 (오른쪽 화면).

공간을 격자로 나누어 칸 경계면마다 공기 속도를 저장하고, 매 스텝 아래 순서로 갱신한다.
(Stam, "Real-Time Fluid Dynamics for Games"; Bridson, "Fluid Simulation for Computer Graphics")

1. 이류: 공기가 자기 속도로 실려 간다. 각 면에서 속도를 거슬러 따라가
   한 스텝 전 출발점의 값을 보간해 온다 (semi-Lagrangian).
   거슬러 갈 때는 midpoint 방법을 쓴다 (강의 04).
2. 소용돌이 보정: 1번의 보간이 뭉갠 소용돌이를 되살리는 힘을 더한다 (수학 04 회전).
3. 경계 조건: 왼쪽 유입 속도, 위·아래 벽, 고체 표면의 속도를 정해 준다.
4. 투영: 공기는 압축되지 않으므로 발산이 0이어야 한다 (수학 04).
   "라플라시안(phi) = 발산"을 풀고, 속도에서 phi의 기울기를 빼서 발산을 없앤다.
5. 연기 이류: 연기 농도도 1번과 같은 방법으로 실어 나른다.

점성(확산) 단계는 넣지 않는다. 공기는 점성이 매우 작고,
1번의 보간 과정에서 생기는 수치 확산이 이미 흐름을 그만큼 퍼뜨린다.

반복이 많은 1·3·4번은 kernels.py(numba 컴파일)에서 계산하고,
면 분류·경계 조건 같은 배열 처리는 numpy로 한다.
"""

import math
import time

import numpy as np

import config
import grid_ops as ops
import kernels
from gust import Gust, smoke_profile

# 경계 종류. 축마다 (낮은 쪽, 높은 쪽)으로 정한다.
INFLOW = "inflow"    # 바람이 돌풍 세기로 들어온다 (x축 왼쪽 끝에만 씀)
OUTFLOW = "outflow"  # 바람이 자유롭게 빠져나간다 (그 바깥의 압력 = 0)
WALL = "wall"        # 통과할 수 없다. 벽을 따라 미끄러지는 흐름은 허용


class GridWind:
    name = "격자 바람"

    def __init__(self, gust: Gust, obstacles, n: int = config.GRID_N,
                 size: float = config.WORLD_SIZE) -> None:
        self.gust = gust
        self.obstacles = obstacles
        self.shape = (n, n)
        self.dim = 2
        self.h = size / n
        self.boundaries = [(INFLOW, OUTFLOW), (WALL, WALL)]
        self.solver = config.PRESSURE_SOLVER

        # 속도: u = faces[0]는 세로 면, v = faces[1]은 가로 면에 저장 (grid_ops 설명 참고)
        self.faces = [np.zeros(ops.face_shape(self.shape, k)) for k in range(self.dim)]
        self.faces[0][:] = gust.speed     # 처음에는 유입 속도로 고르게 채운다
        self.phi = np.zeros(self.shape)   # 압력 x dt / 공기 밀도. 다음 스텝의 출발값으로 재사용
        self.smoke = np.zeros(self.shape)
        self.vorticity = np.zeros(self.shape)  # 칸 중심의 회전 ω [1/s] (히트맵 표시용)
        self.confinement = config.VORTICITY_ENABLED
        self.epsilon = config.VORTICITY_EPSILON

        self._face_offsets = [ops.face_offset(self.dim, k) for k in range(self.dim)]
        self._smoke_inflow = smoke_profile(n)
        self._mask_version = -1

        # 화면 표시·검증용 기록
        self.div_before = 0.0   # 투영 전 최대 발산 [1/s]
        self.div_after = 0.0    # 투영 후 최대 발산 [1/s]
        self.iterations = 0     # 압력 반복 계산 횟수
        self.step_ms = 0.0      # 한 스텝 계산 시간 [ms]

    # ------------------------------------------------------------ 바람 모델 공통 기능
    def step(self, dt: float) -> None:
        start = time.perf_counter()
        self._update_masks()
        self.faces = list(kernels.advect_velocity(self.faces[0], self.faces[1], dt, self.h))
        if self.confinement and self.epsilon > 0.0:
            self._confine_vorticity(dt)
        self._apply_boundaries()
        self._project()
        self._advect_smoke(dt)
        self.vorticity = self._cell_vorticity()
        self.step_ms = (time.perf_counter() - start) * 1000.0

    def velocity_at(self, positions: np.ndarray) -> np.ndarray:
        """positions: (N, 2) 위치 [m] -> (N, 2) 바람 속도 [m/s].

        grid_ops.interpolate(축 개수 무관 numpy 판)와 같은 계산을 numba로 빠르게 한다.
        """
        points = np.ascontiguousarray(positions, dtype=float)
        return kernels.velocity_points(self.faces[0], self.faces[1], points, self.h)

    def is_blocked(self, positions: np.ndarray) -> np.ndarray:
        return self.obstacles.solid_at(positions)

    # ------------------------------------------------------------ 장애물 모양 반영
    def _update_masks(self) -> None:
        """장애물 모양이 바뀌었을 때만 면·칸 분류와 압력 방정식 계수를 다시 만든다."""
        if self._mask_version == self.obstacles.version:
            return
        self._mask_version = self.obstacles.version
        solid = self.obstacles.solid
        self._classify_faces(solid)

        # 출구 없이 막힌 공기는 고체처럼(속도 0) 다룬다. kernels.connected_to_outflow 참고
        reachable = kernels.connected_to_outflow(self._open[0], self._open[1])
        trapped = ~solid & ~reachable
        if trapped.any():
            solid = solid | trapped
            self._classify_faces(solid)
        fluid = ~solid
        self._fluid_f = fluid.astype(float)

        # 압력 방정식 계수 (kernels.py 설명 참고)
        open_u, open_v = self._open
        open_count = open_u[:-1, :] + open_v[:, :-1] + open_u[1:, :] + open_v[:, 1:]
        self._active = fluid & (open_count > 0)   # 압력을 계산할 칸
        self._diag = open_count * self._active
        self._plus_i = np.zeros(self.shape)
        self._plus_i[:-1, :] = -open_u[1:-1, :]
        self._plus_j = np.zeros(self.shape)
        self._plus_j[:, :-1] = -open_v[:, 1:-1]

        self.phi *= self._active
        self.smoke[solid] = 0.0

    def _classify_faces(self, solid: np.ndarray) -> None:
        """면을 '열린 면'과 '속도가 정해진 면'으로 나누고, 고체에 닿은 면을 표시한다."""
        dim = self.dim
        fluid = ~solid

        # 열린 면: 양쪽이 모두 공기인 면 + 공기가 빠져나가는 경계 면.
        # 이 면들만 투영에서 속도가 바뀐다. 나머지(벽, 유입, 고체에 닿은 면)는 속도가 정해져 있다.
        self._open = []
        self._solid_low, self._solid_high = [], []
        for k, (low, high) in enumerate(self.boundaries):
            pad = [(0, 0)] * dim
            pad[k] = (1, 1)
            outside = [(False, False)] * dim
            outside[k] = (low == OUTFLOW, high == OUTFLOW)
            padded = np.pad(fluid, pad, constant_values=outside)
            below = padded[ops.axis_slice(dim, k, slice(None, -1))]
            above = padded[ops.axis_slice(dim, k, slice(1, None))]
            self._open.append((below & above).astype(float))

            # 면의 낮은 쪽 / 높은 쪽 칸이 고체인지 (면 배열 모양)
            pad_low, pad_high = [(0, 0)] * dim, [(0, 0)] * dim
            pad_low[k], pad_high[k] = (1, 0), (0, 1)
            self._solid_low.append(np.pad(solid, pad_low))
            self._solid_high.append(np.pad(solid, pad_high))

    # ------------------------------------------------------------ 소용돌이
    def _cell_vorticity(self) -> np.ndarray:
        """칸 중심의 회전 ω = ∂v/∂x − ∂u/∂y [1/s]. 양수면 반시계, 음수면 시계 방향으로 돈다.

        면 속도를 칸 중심으로 평균한 뒤 중앙 차분으로 미분한다 (Bridson 노트 식 5.6).
        고체 칸과 막힌 공기 칸은 0으로 둔다.
        """
        u, v = self.faces
        u_center = 0.5 * (u[:-1, :] + u[1:, :])
        v_center = 0.5 * (v[:, :-1] + v[:, 1:])
        omega = np.gradient(v_center, self.h, axis=0) - np.gradient(u_center, self.h, axis=1)
        return omega * self._fluid_f

    def _confine_vorticity(self, dt: float) -> None:
        """소용돌이 보정: 소용돌이를 유지하는 방향의 힘을 더한다.

        이류의 보간은 이웃 값의 평균이라 소용돌이를 조금씩 뭉갠다(수치 소산).
        소용돌이가 센 곳(|ω|가 큰 곳)을 가리키는 단위벡터 N을 구하고,
        N × ω 방향으로 밀면 회전이 커지는 쪽으로 힘이 작용한다.
            N = ∇|ω| / (‖∇|ω|‖ + 1e-20),   f = ε · h · (N × ω)
        2D에서 ω는 화면에 수직인 축이라 N × ω = (N_y·ω, −N_x·ω)다.
        h를 곱해서 격자를 촘촘히 할수록 이 힘이 0으로 간다.
        """
        omega = self._cell_vorticity()
        magnitude = np.abs(omega)
        grad_x = np.gradient(magnitude, self.h, axis=0)
        grad_y = np.gradient(magnitude, self.h, axis=1)
        length = np.sqrt(grad_x ** 2 + grad_y ** 2) + 1e-20
        scale = self.epsilon * self.h
        force_x = scale * (grad_y / length) * omega * self._fluid_f
        force_y = -scale * (grad_x / length) * omega * self._fluid_f

        # 칸 중심의 힘을 양옆 면으로 평균해 속도에 더한다 (가장자리 면은 경계 조건이 정함).
        u, v = self.faces
        u[1:-1, :] += dt * 0.5 * (force_x[:-1, :] + force_x[1:, :])
        v[:, 1:-1] += dt * 0.5 * (force_y[:, :-1] + force_y[:, 1:])

    # ------------------------------------------------------------ 경계 조건
    def _apply_boundaries(self) -> None:
        dim = self.dim
        for k, (low, high) in enumerate(self.boundaries):
            for side, kind in ((0, low), (-1, high)):
                edge = ops.axis_slice(dim, k, side)
                if kind == WALL:
                    self.faces[k][edge] = 0.0
                elif kind == INFLOW:
                    self.faces[k][edge] = self.gust.speed
                # OUTFLOW 면은 투영이 정한다.

        # 고체에 닿은 면의 속도 = 고체 속도. 움직이는 고체는 여기서 공기를 밀어낸다.
        solid_velocity = self.obstacles.solid_velocity
        for k in range(dim):
            low, high = self._solid_low[k], self._solid_high[k]
            pad_low, pad_high = [(0, 0)] * dim, [(0, 0)] * dim
            pad_low[k], pad_high[k] = (1, 0), (0, 1)
            v_low = np.pad(solid_velocity[k], pad_low)
            v_high = np.pad(solid_velocity[k], pad_high)
            value = np.where(low & high, 0.5 * (v_low + v_high), np.where(low, v_low, v_high))
            touching = low | high
            self.faces[k][touching] = value[touching]

    # ------------------------------------------------------------ 투영
    def _project(self) -> None:
        # A(phi) = -h^2 x 발산 을 풀면, 속도에서 phi의 기울기를 뺐을 때 발산이 0이 된다.
        divergence = ops.divergence(self.faces, self.h)
        self.div_before = self._max_divergence(divergence)
        h2 = self.h ** 2
        rhs = -h2 * divergence * self._active
        start = self.phi * self._active   # 이전 스텝의 답에서 출발 (흐름이 천천히 바뀌므로 빠름)
        # Jacobi는 게임에서 흔한 대로 정해진 횟수만 반복한다 (비교 실험용, J 키).
        max_iter = config.JACOBI_ITERATIONS if self.solver == "jacobi" else config.PRESSURE_MAX_ITER
        self.phi, self.iterations = kernels.solve_pressure(
            self._diag, self._plus_i, self._plus_j, rhs, start,
            config.PRESSURE_TOLERANCE * h2, max_iter,
            kernels.SOLVER_CODES[self.solver])

        for k in range(self.dim):
            self.faces[k] -= self._open[k] * ops.face_gradient(self.phi, k, self.h)
        self.div_after = self._max_divergence(ops.divergence(self.faces, self.h))

    def _max_divergence(self, divergence: np.ndarray) -> float:
        return float(np.abs(divergence[self._active]).max()) if self._active.any() else 0.0

    # ------------------------------------------------------------ 연기
    def _advect_smoke(self, dt: float) -> None:
        smoke = kernels.advect_scalar(self.smoke, self.faces[0], self.faces[1], dt, self.h)
        smoke *= math.exp(-dt / config.SMOKE_DECAY_TIME)
        smoke[0, :] = self._smoke_inflow   # 왼쪽 끝에서 연기 띠가 계속 들어온다
        smoke[self.obstacles.solid] = 0.0
        self.smoke = smoke
