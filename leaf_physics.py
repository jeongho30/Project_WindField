"""낙엽 물리: numba로 컴파일한 반복문.

낙엽 한 장 = 얇은 판. 2D 옆모습에서는 길이 L인 선분으로 보인다.
- 상태: 중심 위치, 속도, 각도, 각속도. 관성모멘트는 얇은 막대로 보고 m L^2 / 12 (강의 07)
- 힘: 중력 + 판의 양 끝점 두 곳에서 따로 계산한 항력
  * 끝점의 속도 = 중심 속도 + 회전 때문에 생기는 속도 (ω × r)
  * 상대 바람 = 그 위치의 바람 - 끝점의 속도
  * 상대 바람을 판에 수직인 성분과 판을 따라가는 성분으로 나눈다 (내적, 수학 07).
    수직 성분은 넓은 면으로 맞으므로 항력 계수가 훨씬 크다.
  * 토크 = 중심에서 끝점까지의 벡터 × 끝점의 힘 (2D 외적, 수학 08)
  두 끝점의 바람이 다르면(장애물 뒤 소용돌이 등) 힘이 달라 토크가 생기고 판이 돈다.
- 적분: semi-implicit Euler (강의 04). 가벼운 판은 항력에 아주 빨리 반응해서
  1/60초 한 번에 적분하면 값이 튄다. 그래서 한 스텝을 여러 부분 스텝으로 나눈다.
- 충돌: 끝점이 땅이나 고체 칸에 들어가면 밖으로 밀어내고, 접촉점에 충격량을 주어
  속도와 각속도를 함께 바꾼다 (토크를 포함한 충격량 충돌 반응, 강의 07). 마찰도 넣는다.
  움직이는 장애물에 맞으면 그 속도를 기준으로 튕겨 나간다.
"""

import math

import numpy as np
from numba import njit


@njit(cache=True)
def find_contact(px, py, solid, solid_velocity, h, world):
    """점 (px, py)가 땅이나 고체 칸 안이면 밀어낼 방향(법선), 깊이, 그 고체의 속도를 돌려준다.

    고체 칸 안이면 네 면 중 '바깥이 비어 있는 면' 가운데 가장 가까운 면으로 밀어낸다.
    땅에 누운 낙엽은 끝점이 땅보다 살짝 아래에 있으므로, 땅보다 고체 칸을 먼저 검사한다.
    (땅을 먼저 보면 땅 위를 미끄러지던 낙엽이 옆의 장애물 밑동으로 파고든다.)
    반환: (부딪혔는지, 법선 x, 법선 y, 깊이, 고체 속도 x, 고체 속도 y)
    """
    if px < 0.0 or px >= world or py >= world:
        if py < 0.0:
            return True, 0.0, 1.0, -py, 0.0, 0.0
        return False, 0.0, 0.0, 0.0, 0.0, 0.0
    n = solid.shape[0]
    i = min(int(px / h), n - 1)
    j = min(int(max(py, 0.0) / h), n - 1)
    if not solid[i, j]:
        if py < 0.0:
            return True, 0.0, 1.0, -py, 0.0, 0.0
        return False, 0.0, 0.0, 0.0, 0.0, 0.0

    best = 1e30
    normal_x, normal_y = 0.0, 1.0
    if i == 0 or not solid[i - 1, j]:
        d = px - i * h
        if d < best:
            best, normal_x, normal_y = d, -1.0, 0.0
    if i == n - 1 or not solid[i + 1, j]:
        d = (i + 1) * h - px
        if d < best:
            best, normal_x, normal_y = d, 1.0, 0.0
    if j > 0 and not solid[i, j - 1]:          # j == 0 아래는 땅이라 비어 있지 않다
        d = py - j * h
        if d < best:
            best, normal_x, normal_y = d, 0.0, -1.0
    if j == n - 1 or not solid[i, j + 1]:
        d = (j + 1) * h - py
        if d < best:
            best, normal_x, normal_y = d, 0.0, 1.0
    if best == 1e30:
        # 사방이 고체인 깊은 곳: 위로 밀어 올린다
        best, normal_x, normal_y = (j + 1) * h - py, 0.0, 1.0
    return True, normal_x, normal_y, best + 1e-4, solid_velocity[0, i, j], solid_velocity[1, i, j]


@njit(cache=True)
def step(pos, vel, angle, omega, touching, wind_ends, dt, substeps, solid, solid_velocity, h,
         params):
    """낙엽 전체를 dt만큼 진행한다. 배열은 그 자리에서 바뀐다.

    wind_ends: (N, 2, 2) 각 낙엽의 앞 끝점(+L/2)과 뒤 끝점(-L/2)에서 읽은 바람 속도.
    한 스텝 동안 낙엽이 움직이는 거리는 격자 한 칸보다 작으므로 스텝 처음 값을 계속 쓴다.
    touching: (N,) 이번 스텝에 땅이나 고체에 한 번이라도 닿았는지 (결과)
    """
    (mass, inertia, half_length, half_area, rho, drag_normal, drag_tangent, gravity,
     restitution, friction, max_rel_speed, max_omega, world) = params
    sub_dt = dt / substeps
    inv_mass = 1.0 / mass
    inv_inertia = 1.0 / inertia

    for k in range(pos.shape[0]):
        touching[k] = False
        for _ in range(substeps):
            c = math.cos(angle[k])
            s = math.sin(angle[k])
            # 판 방향 t = (c, s), 판의 법선 n = (-s, c)

            # ---------------- 힘과 토크
            force_x = 0.0
            force_y = -mass * gravity
            torque = 0.0
            for e in range(2):
                side = 1.0 if e == 0 else -1.0
                rx = side * half_length * c
                ry = side * half_length * s
                point_vx = vel[k, 0] - omega[k] * ry
                point_vy = vel[k, 1] + omega[k] * rx
                rel_x = wind_ends[k, e, 0] - point_vx
                rel_y = wind_ends[k, e, 1] - point_vy
                speed = math.sqrt(rel_x * rel_x + rel_y * rel_y)
                if speed > max_rel_speed:
                    rel_x *= max_rel_speed / speed
                    rel_y *= max_rel_speed / speed
                    speed = max_rel_speed
                v_normal = -rel_x * s + rel_y * c     # 판에 수직인 성분
                v_tangent = rel_x * c + rel_y * s     # 판을 따라가는 성분
                k_normal = 0.5 * rho * half_area * drag_normal * abs(v_normal)
                k_tangent = 0.5 * rho * half_area * drag_tangent * speed
                fx = k_normal * v_normal * (-s) + k_tangent * v_tangent * c
                fy = k_normal * v_normal * c + k_tangent * v_tangent * s
                force_x += fx
                force_y += fy
                torque += rx * fy - ry * fx

            # ---------------- semi-implicit Euler: 속도 먼저, 그 속도로 위치
            vel[k, 0] += force_x * inv_mass * sub_dt
            vel[k, 1] += force_y * inv_mass * sub_dt
            omega[k] += torque * inv_inertia * sub_dt
            omega[k] = min(max(omega[k], -max_omega), max_omega)
            pos[k, 0] += vel[k, 0] * sub_dt
            pos[k, 1] += vel[k, 1] * sub_dt
            angle[k] += omega[k] * sub_dt

            # ---------------- 충돌: 두 끝점을 차례로 검사
            c = math.cos(angle[k])
            s = math.sin(angle[k])
            for e in range(2):
                side = 1.0 if e == 0 else -1.0
                rx = side * half_length * c
                ry = side * half_length * s
                hit, nx, ny, depth, wall_vx, wall_vy = find_contact(
                    pos[k, 0] + rx, pos[k, 1] + ry, solid, solid_velocity, h, world)
                if not hit:
                    continue
                touching[k] = True
                # 겹친 만큼 판 전체를 밀어낸다
                pos[k, 0] += nx * depth
                pos[k, 1] += ny * depth

                # 접촉점이 고체 쪽으로 들어가고 있으면 법선 방향 충격량
                rel_x = vel[k, 0] - omega[k] * ry - wall_vx
                rel_y = vel[k, 1] + omega[k] * rx - wall_vy
                v_in = rel_x * nx + rel_y * ny
                if v_in >= 0.0:
                    continue
                r_cross_n = rx * ny - ry * nx
                impulse = -(1.0 + restitution) * v_in / (inv_mass + r_cross_n ** 2 * inv_inertia)
                vel[k, 0] += impulse * nx * inv_mass
                vel[k, 1] += impulse * ny * inv_mass
                omega[k] += r_cross_n * impulse * inv_inertia

                # 마찰: 미끄러지는 방향의 반대로, 법선 충격량 x 마찰계수까지만
                tx, ty = -ny, nx
                rel_x = vel[k, 0] - omega[k] * ry - wall_vx
                rel_y = vel[k, 1] + omega[k] * rx - wall_vy
                v_slide = rel_x * tx + rel_y * ty
                r_cross_t = rx * ty - ry * tx
                slide_impulse = -v_slide / (inv_mass + r_cross_t ** 2 * inv_inertia)
                limit = friction * impulse
                slide_impulse = min(max(slide_impulse, -limit), limit)
                vel[k, 0] += slide_impulse * tx * inv_mass
                vel[k, 1] += slide_impulse * ty * inv_mass
                omega[k] += r_cross_t * slide_impulse * inv_inertia


def warmup() -> None:
    """작은 입력으로 한 번 불러 컴파일(또는 저장된 결과 불러오기)을 끝내 둔다."""
    n = 4
    params = (0.001, 1e-6, 0.05, 0.004, 1.2, 1.2, 0.1, 9.81, 0.2, 0.5, 25.0, 80.0, 0.4)
    step(np.ones((1, 2)) * 0.2, np.zeros((1, 2)), np.zeros(1), np.zeros(1),
         np.zeros(1, dtype=np.bool_), np.zeros((1, 2, 2)), 0.01, 2,
         np.zeros((n, n), dtype=np.bool_), np.zeros((2, n, n)), 0.1, params)
