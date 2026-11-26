"""격자 바람의 무거운 계산: numba로 컴파일한 반복문 (2D).

numpy 배열 연산은 64x64처럼 작은 배열에서도 연산을 한 번 부를 때마다 드는 비용이 있다.
압력 계산은 한 스텝에 수십~수백 번 반복하므로 numpy로는 한 스텝에 약 50 ms가 걸렸다.
그래서 반복이 많은 부분만 numba로 기계어로 컴파일해 C 수준 속도로 돌린다.
(처음 실행할 때 컴파일하고, 결과를 __pycache__에 저장해 다음부터는 바로 불러온다.)

배열 배치는 grid_ops.py와 같은 2D 엇갈린 격자다. h는 격자 한 칸 크기 [m].
- u: (nx + 1, ny)  x 방향 속도. 위치 (i*h, (j+0.5)*h)
- v: (nx, ny + 1)  y 방향 속도. 위치 ((i+0.5)*h, j*h)
- 스칼라(압력, 연기): (nx, ny). 위치 ((i+0.5)*h, (j+0.5)*h)
"""

import math

import numpy as np
from numba import njit

# 압력 계산 방법
JACOBI = 0   # 각 칸을 이웃 값으로 다시 계산하는 일을 되풀이
CG = 1       # 켤레 기울기법
MICCG = 2    # MIC(0) 전처리를 붙인 켤레 기울기법 (Bridson, 4장)

SOLVER_CODES = {"jacobi": JACOBI, "cg": CG, "miccg": MICCG}


# ---------------------------------------------------------------- 보간과 역추적
@njit(cache=True)
def sample(field, offset_x, offset_y, x, y, inv_h):
    """격자 값 field를 위치 (x, y)에서 쌍선형 보간한다. 격자 밖은 가장자리 값으로 자른다."""
    nx, ny = field.shape
    gx = min(max(x * inv_h - offset_x, 0.0), nx - 1.0)
    gy = min(max(y * inv_h - offset_y, 0.0), ny - 1.0)
    i = min(int(gx), nx - 2)
    j = min(int(gy), ny - 2)
    fx = gx - i
    fy = gy - j
    return ((1.0 - fx) * (1.0 - fy) * field[i, j] + fx * (1.0 - fy) * field[i + 1, j]
            + (1.0 - fx) * fy * field[i, j + 1] + fx * fy * field[i + 1, j + 1])


@njit(cache=True)
def velocity(u, v, x, y, inv_h):
    return sample(u, 0.0, 0.5, x, y, inv_h), sample(v, 0.5, 0.0, x, y, inv_h)


@njit(cache=True)
def trace_back(u, v, x, y, dt, inv_h):
    """(x, y)에서 바람을 거슬러 dt만큼 따라간 출발점 (midpoint 방법, 강의 04)."""
    vx, vy = velocity(u, v, x, y, inv_h)
    mid_x = x - 0.5 * dt * vx
    mid_y = y - 0.5 * dt * vy
    vx, vy = velocity(u, v, mid_x, mid_y, inv_h)
    return x - dt * vx, y - dt * vy


@njit(cache=True)
def velocity_points(u, v, positions, h):
    """여러 위치 (N, 2)의 바람 속도 (N, 2). 먼지·낙엽·화살표가 매 프레임 부른다."""
    inv_h = 1.0 / h
    out = np.empty_like(positions)
    for n in range(positions.shape[0]):
        vx, vy = velocity(u, v, positions[n, 0], positions[n, 1], inv_h)
        out[n, 0] = vx
        out[n, 1] = vy
    return out


# ---------------------------------------------------------------- 이류 (semi-Lagrangian)
@njit(cache=True)
def advect_velocity(u, v, dt, h):
    """공기가 자기 속도로 실려 가는 것을 계산한다. 각 면에서 거슬러 간 출발점의 값을 가져온다."""
    inv_h = 1.0 / h
    new_u = np.empty_like(u)
    new_v = np.empty_like(v)
    for i in range(u.shape[0]):
        for j in range(u.shape[1]):
            bx, by = trace_back(u, v, i * h, (j + 0.5) * h, dt, inv_h)
            new_u[i, j] = sample(u, 0.0, 0.5, bx, by, inv_h)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            bx, by = trace_back(u, v, (i + 0.5) * h, j * h, dt, inv_h)
            new_v[i, j] = sample(v, 0.5, 0.0, bx, by, inv_h)
    return new_u, new_v


@njit(cache=True)
def advect_scalar(q, u, v, dt, h):
    """칸 중심 스칼라(연기 농도)를 바람으로 실어 나른다."""
    inv_h = 1.0 / h
    out = np.empty_like(q)
    for i in range(q.shape[0]):
        for j in range(q.shape[1]):
            bx, by = trace_back(u, v, (i + 0.5) * h, (j + 0.5) * h, dt, inv_h)
            out[i, j] = sample(q, 0.5, 0.5, bx, by, inv_h)
    return out


# ---------------------------------------------------------------- 압력 방정식 A x = b
# A는 '열린 면으로만 연결된 라플라시안'에 -h^2를 곱한 행렬이다 (수학 04).
#   diag[i, j]   = 그 칸의 열린 면 개수
#   plus_i[i, j] = 칸 (i, j)와 (i+1, j) 사이 면이 열려 있으면 -1, 아니면 0
#   plus_j[i, j] = 칸 (i, j)와 (i, j+1) 사이 면이 열려 있으면 -1, 아니면 0
# 압력을 계산하지 않는 칸(고체 등)은 diag = 0이다.

@njit(cache=True)
def apply_matrix(diag, plus_i, plus_j, s, out):
    """out = A s"""
    nx, ny = s.shape
    for i in range(nx):
        for j in range(ny):
            value = diag[i, j] * s[i, j]
            if i > 0:
                value += plus_i[i - 1, j] * s[i - 1, j]
            if i < nx - 1:
                value += plus_i[i, j] * s[i + 1, j]
            if j > 0:
                value += plus_j[i, j - 1] * s[i, j - 1]
            if j < ny - 1:
                value += plus_j[i, j] * s[i, j + 1]
            out[i, j] = value


@njit(cache=True)
def build_mic_preconditioner(diag, plus_i, plus_j):
    """MIC(0) 전처리: A를 근사하는 하삼각 행렬 L (A ≈ L L^T)의 대각 성분 역수를 만든다.

    CG는 '문제가 얼마나 찌그러져 있는지(조건수)'에 따라 반복 횟수가 정해지는데,
    격자가 커질수록 조건수가 커져 반복이 많아진다. A와 비슷하지만 풀기 쉬운 행렬로
    문제를 미리 펴 주면 반복 횟수가 크게 줄어든다.
    """
    tau = 0.97     # MIC의 보정 비율 (Bridson 권장값)
    safety = 0.25  # 값이 너무 작아지면 보통 IC로 되돌리는 기준
    nx, ny = diag.shape
    precon = np.zeros_like(diag)
    for i in range(nx):
        for j in range(ny):
            if diag[i, j] == 0.0:
                continue
            e = diag[i, j]
            if i > 0:
                a = plus_i[i - 1, j] * precon[i - 1, j]
                e -= a * a + tau * plus_i[i - 1, j] * plus_j[i - 1, j] * precon[i - 1, j] ** 2
            if j > 0:
                a = plus_j[i, j - 1] * precon[i, j - 1]
                e -= a * a + tau * plus_j[i, j - 1] * plus_i[i, j - 1] * precon[i, j - 1] ** 2
            if e < safety * diag[i, j]:
                e = diag[i, j]
            precon[i, j] = 1.0 / math.sqrt(e)
    return precon


@njit(cache=True)
def apply_preconditioner(precon, plus_i, plus_j, r, q, z):
    """z = (L L^T)^-1 r. 앞에서부터 L q = r을 풀고, 뒤에서부터 L^T z = q를 푼다."""
    nx, ny = r.shape
    for i in range(nx):
        for j in range(ny):
            if precon[i, j] == 0.0:
                q[i, j] = 0.0
                continue
            t = r[i, j]
            if i > 0:
                t -= plus_i[i - 1, j] * precon[i - 1, j] * q[i - 1, j]
            if j > 0:
                t -= plus_j[i, j - 1] * precon[i, j - 1] * q[i, j - 1]
            q[i, j] = t * precon[i, j]
    for i in range(nx - 1, -1, -1):
        for j in range(ny - 1, -1, -1):
            if precon[i, j] == 0.0:
                z[i, j] = 0.0
                continue
            t = q[i, j]
            if i < nx - 1:
                t -= plus_i[i, j] * precon[i, j] * z[i + 1, j]
            if j < ny - 1:
                t -= plus_j[i, j] * precon[i, j] * z[i, j + 1]
            z[i, j] = t * precon[i, j]


@njit(cache=True)
def solve_pressure(diag, plus_i, plus_j, rhs, x, tolerance, max_iter, method):
    """A x = rhs를 푼다. x는 출발값(이전 스텝의 답)이며 그 자리에서 바뀐다.

    남은 값 r = rhs - A x 의 최댓값이 tolerance 아래가 되면 멈춘다.
    반환: (x, 반복 횟수)
    """
    work = np.empty_like(rhs)
    apply_matrix(diag, plus_i, plus_j, x, work)
    r = rhs - work
    if np.abs(r).max() <= tolerance:
        return x, 0

    if method == JACOBI:
        nx, ny = rhs.shape
        for iteration in range(1, max_iter + 1):
            for i in range(nx):
                for j in range(ny):
                    if diag[i, j] > 0.0:
                        x[i, j] += r[i, j] / diag[i, j]
            apply_matrix(diag, plus_i, plus_j, x, work)
            r = rhs - work
            if np.abs(r).max() <= tolerance:
                return x, iteration
        return x, max_iter

    # 켤레 기울기법: 남은 오차를 서로 겹치지 않는 방향으로 하나씩 없애 간다.
    use_mic = method == MICCG
    precon = build_mic_preconditioner(diag, plus_i, plus_j) if use_mic else np.zeros_like(diag)
    q = np.zeros_like(rhs)
    z = np.empty_like(rhs)
    if use_mic:
        apply_preconditioner(precon, plus_i, plus_j, r, q, z)
    else:
        z[:] = r
    direction = z.copy()
    rz = np.sum(r * z)
    for iteration in range(1, max_iter + 1):
        apply_matrix(diag, plus_i, plus_j, direction, work)
        alpha = rz / np.sum(direction * work)
        x += alpha * direction
        r -= alpha * work
        if np.abs(r).max() <= tolerance:
            return x, iteration
        if use_mic:
            apply_preconditioner(precon, plus_i, plus_j, r, q, z)
        else:
            z[:] = r
        rz_new = np.sum(r * z)
        direction = z + (rz_new / rz) * direction
        rz = rz_new
    return x, max_iter


@njit(cache=True)
def connected_to_outflow(open_u, open_v):
    """공기가 빠져나가는 경계(오른쪽 끝)와 열린 면으로 이어진 칸을 찾는다 (너비 우선 탐색).

    장애물로 완전히 둘러싸여 출구가 없는 공기는 들어온 만큼 나갈 수 없어서
    압력 방정식의 답이 없다. 이런 칸은 따로 골라내 '움직이지 않는 공기'로 다룬다.
    """
    nx = open_v.shape[0]
    ny = open_u.shape[1]
    reached = np.zeros((nx, ny), dtype=np.bool_)
    stack_i = np.empty(nx * ny, dtype=np.int64)
    stack_j = np.empty(nx * ny, dtype=np.int64)
    top = 0
    for j in range(ny):
        if open_u[nx, j] > 0.0:
            reached[nx - 1, j] = True
            stack_i[top] = nx - 1
            stack_j[top] = j
            top += 1
    while top > 0:
        top -= 1
        i = stack_i[top]
        j = stack_j[top]
        # 네 방향 이웃 중 열린 면으로 이어진 칸
        for di, dj, face_open in ((-1, 0, open_u[i, j]),
                                  (1, 0, open_u[i + 1, j]),
                                  (0, -1, open_v[i, j]),
                                  (0, 1, open_v[i, j + 1])):
            ni = i + di
            nj = j + dj
            if face_open > 0.0 and 0 <= ni < nx and 0 <= nj < ny and not reached[ni, nj]:
                reached[ni, nj] = True
                stack_i[top] = ni
                stack_j[top] = nj
                top += 1
    return reached


def warmup() -> None:
    """모든 함수를 작은 배열로 한 번씩 불러 컴파일(또는 저장된 결과 불러오기)을 끝내 둔다."""
    n = 4
    u = np.ones((n + 1, n))
    v = np.zeros((n, n + 1))
    q = np.zeros((n, n))
    advect_velocity(u, v, 0.01, 0.1)
    advect_scalar(q, u, v, 0.01, 0.1)
    velocity_points(u, v, np.zeros((2, 2)), 0.1)
    diag = np.full((n, n), 4.0)
    plus = -np.ones((n, n))
    for method in (JACOBI, CG, MICCG):
        solve_pressure(diag, plus, plus, np.ones((n, n)), np.zeros((n, n)), 1e-6, 5, method)
    connected_to_outflow(u, np.ones((n, n + 1)))
