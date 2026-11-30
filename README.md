# Wind Field & Air Flow Interaction

바람과 상호작용하는 물체 시뮬레이션 (SWCON211 게임프로그래밍입문 Project #2)

게임 속 바람은 보통 장애물과 상관없이 공간 전체에 같은 힘으로 작용한다.
이 프로젝트는 화면을 좌우로 나눠 두 바람 모델을 같은 조건에서 비교한다.

- **왼쪽, 기본 바람:** 공간 전체에 같은 바람 + 돌풍. 장애물을 그대로 통과한다.
- **오른쪽, 격자 바람:** 엇갈린 격자(MAC) 위의 비압축 공기 흐름. 장애물을 돌아가고,
  뒤쪽에 바람 그늘과 소용돌이가 생긴다. 압력은 MIC(0) 전처리 켤레 기울기법으로 푼다.

두 화면에는 같은 낙엽이 똑같이 뿌려진다. 낙엽은 회전하는 얇은 판으로, 두 끝점에서 바람을 읽어
항력과 토크를 계산하고, 벽·땅과는 토크를 포함한 충격량으로 부딪힌다. 파란 장애물은 마우스로 끌 수 있고,
오른쪽 화면에서는 움직이는 장애물이 주변 공기를 밀어낸다.

![장면 1, 벽 하나: 왼쪽 기본 바람은 벽을 통과하고, 오른쪽 격자 바람은 벽 뒤에 바람 그늘을 만든다](docs/img/wall_smoke.png)

## 실행

Windows 11, Python 3.14에서 확인했다.

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```

처음 실행할 때 numba가 계산 코드를 컴파일하느라 10초쯤 걸린다. 다음부터는 저장된 결과를 써서 빨리 뜬다.

## 조작

| 입력 | 동작 |
|---|---|
| ↑ / ↓ | 바람 세기 |
| 0 ~ 3 | 장면: 장애물 없음, 벽 하나, 떠 있는 상자, 틈 있는 벽 |
| Space | 낙엽 뿌리기 (누르고 있으면 계속) |
| 마우스 왼쪽 | 파란 장애물 잡고 끌기 / 빈 곳에서 끌면 벽 칠하기 |
| 마우스 오른쪽 | 벽 지우기 |
| M | 파란 장애물 숨기기 / 보이기 |
| V / D / C | 바람 화살표 / 연기 / 소용돌이(회전) 히트맵 켜고 끄기 |
| G | 소용돌이 보정 켜고 끄기 (오른쪽 화면) |
| J | 압력 풀이 바꾸기: MICCG ↔ Jacobi 40회 (비교용) |
| R | 초기화 |
| H | 도움말 |
| F12 | 스크린샷 저장 (`screenshots/`) |
| Esc | 종료 |

## 실행 파일 만들기

```bash
.venv\Scripts\python -m pip install pyinstaller
.venv\Scripts\pyinstaller --noconfirm --onefile --windowed --name WindField --specpath build --workpath build/work --distpath dist main.py
```

결과: `dist/WindField.exe`

실행 파일도 첫 실행에 numba 컴파일로 10~20초 걸린다. 서명하지 않은 파일이라 Windows SmartScreen이 막으면 "추가 정보 → 실행"을 누른다.

## 파일 구성

| 파일 | 내용 |
|---|---|
| `main.py` | 게임 루프(고정 dt 누적), 입력, 두 화면 묶음(`World`) |
| `config.py` | 단위 규칙과 모든 설정값 |
| `scene.py` | 화면 하나 = 바람 모델 + 물체. 바람 모델 공통 기능(`WindModel`) |
| `wind_uniform.py` | 기본 바람: 위치와 상관없이 같은 속도 |
| `wind_grid.py` | 격자 바람: 이류 → 소용돌이 보정 → 경계 조건 → 압력 투영 → 연기 이류 |
| `grid_ops.py` | 격자 numpy 연산: 격자점 위치, 보간, 발산, 기울기 |
| `kernels.py` | numba로 컴파일한 반복 계산: 이류, 압력 풀이(MIC(0)-PCG, CG, Jacobi), 바람 읽기 |
| `gust.py` | 돌풍: 사인파 3개 + Ornstein–Uhlenbeck 무작위 변화 |
| `bodies.py` | 먼지 입자, 낙엽 상태 배열과 뿌리기 |
| `leaf_physics.py` | 낙엽 물리(numba): 두 끝점 항력·토크, 부분 스텝 적분, 회전을 포함한 충격량 충돌 |
| `obstacles.py` | 고체 칸·고체 속도, 장면 프리셋, 끄는 장애물, 칠하기 |
| `render.py` | 그리기: 바람 화살표, 연기, 회전 히트맵, HUD, 도움말 |
| `experiments/` | 화면 없이 돌리는 검증 실험과 결과(`results/`) |
| `docs/` | 캡처 이미지와 해설 문서 |

## 검증 실험

화면 없이 돌리는 스크립트. 결과는 `experiments/results/`에 저장된다.

```bash
.venv\Scripts\python experiments\verify.py
.venv\Scripts\python experiments\integrators.py
.venv\Scripts\python experiments\vorticity.py
```
