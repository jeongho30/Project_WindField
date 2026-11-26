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

## 실행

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

## 검증 실험

화면 없이 돌리는 스크립트. 결과는 `experiments/results/`에 저장된다.

```bash
.venv\Scripts\python experiments\verify.py
.venv\Scripts\python experiments\integrators.py
.venv\Scripts\python experiments\vorticity.py
```
