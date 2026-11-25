# Wind Field & Air Flow Interaction

바람과 상호작용하는 물체 시뮬레이션 (SWCON211 게임프로그래밍입문 Project #2)

게임 속 바람은 보통 장애물과 상관없이 공간 전체에 같은 힘으로 작용한다.
이 프로젝트는 화면을 좌우로 나눠 두 바람 모델을 같은 조건에서 비교한다.

- **왼쪽, 기본 바람:** 공간 전체에 같은 바람 + 돌풍. 장애물을 그대로 통과한다.
- **오른쪽, 격자 바람:** 격자 기반 공기 흐름. 장애물을 돌아가고 뒤쪽에 바람 그늘과 소용돌이가 생긴다.

## 실행

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
```

## 조작

| 키 | 동작 |
|---|---|
| ↑ / ↓ | 바람 세기 |
| V | 바람 화살표 켜고 끄기 |
| R | 초기화 |
| F12 | 스크린샷 저장 (`screenshots/`) |
| Esc | 종료 |
