# `ras2` 문 선분(Doorway Segment) 수직 정렬 및 3×3×3 cm 블록 경계 배치 (2026-12-08)

실물 `ras2` (MasterPi)에서 **초록 벽 사이의 문 틈 선분을 실시간 RGB 비주얼 서보잉으로 추적·수직 정렬**하고,
**3×3×3 cm 빨간 큐브를 문 경계 선분 정중앙에 정확히 내려놓는 기능**을 구현·실물 검증한 기록입니다.

---

## 1. 주요 구현 내용

### 1) 문 틈(Doorway Segment) 검출 개선 — `ras1_door_observation.py`
- **역광 청록 벽 대응**: `directed_wall_masks`에 `teal_green` HSV 대역 `(85, 110, 12)..(108, 255, 220)` 추가.
- **90° 코너 인접 문 및 완만한 각도 기둥 지원**: `opening_on_wall`에서 기둥 근접 스트립(`range(6, 80, 5)`), 보정 경계 클리핑 필터(`projection.maps`), 좁은 화각(`ugrp1`) 대응, 한쪽 기둥 경사 허용(`slope <= 0.55` when opposite `<= 0.36`) 적용.
- 단위 테스트 49/49 통과 (`test_directed_door.py` + `test_ras1_door_approach.py`), 저장 실물 캡처(`ras2`, `ugrp1`) 오탐 0건 검증.

### 2) 실시간 문 선분 수직·중앙 정렬기 — `track_door_segment.py`
- 취약한 장거리 오도메트리 지도 의존을 제거하고, `face_align.py`의 orbit-and-center 법칙을 문 선분에 적용:
  1. **방향별 팬 탐색 + 회전 (`SURVEY_PANS` / `scan_turn`, `wrist=740` 고정)**
  2. **정면 전환 (`pan=1500`)**
  3. **`DoorSegmentAligner`**: 문 선분 중앙 유지(`turn`) + 수직 공전(`lat`) + 중앙 보정 + 거리 정지(`--stop-distance-cm`) + `--unwind <result.json>` 원위치 복귀 지원.

### 3) 문 선분 위 3×3×3 cm 큐브 정밀 배치 — `track_door_segment.py --place-on-door-line`
- `ras2` 캘리브레이션 기구학(`geometry.py`: `LINK_1..3`, `GRIPPER_LINK=10.0cm`, `ROBOT_BASE_FLOOR_HEIGHT_CM=3.25cm`, `SERVO_DEVIATION`, `solve_ik`)과 실행 중 실측 전진 보폭(`~3.15 cm/pulse`)을 결합:
  - 정렬 완료 거리 `D`에서 직진 펄스 수 `n_fwd` 계산(차체 전면 선분 앞 여유 확보).
  - 남은 거리(`13.2–16.5 cm`)와 잔여 횡오차(`lateral_m`)를 베이스 팬(`servo 6`) + `solve_ik`로 보정.
  - 바닥 간섭 없는 3단계 하강(`hover 8.0 cm → mid 4.5 cm → drop 1.7 cm`, 60개 조합 시뮬레이션 최저 중간 높이 `1.68 cm`) → 집게 개방(`2000`) → 3단계 상승 → `n_fwd` 후진 → 검증 사진(`post-place-verify`) 자동 촬영.

### 4) 블록 집기 연동 실험 파일
- `pick_and_place_door.py`: 나무 바닥 고채도 빨강 필터(`LAB A>=175`) + `red_block_20261112/task_runner.py` → `track_door_segment.py --place-on-door-line` 연결 스크립트.
- `configs/ras2_oof_20261208.json`: 릴리스 `ras1-out-of-fov-pick-20261208` (`histmask-8k` ACT + `FaceAligner`)을 `ras2` 바퀴·서보 보정 및 나무 바닥 반사광 필터(`red_sat_min=175, red_glare_sat_min=60, red_glare_v_min=245`)에 맞춰 구성한 프로파일.

---

## 2. 실물 검증 결과 (`ras2`, 2026-12-08)

| 항목 | 실행 ID | 결과 | 핵심 계측치 | 검증 사진 |
|---|---|---|---|---|
| 오른쪽 문 선분 수직·중앙 정렬 | `seg-door-ras2-20261208-2056` | **성공** (`aligned_to_door_segment`, exit 0) | `yaw_err=+2.66°`, `lat=-2.16 cm`, `dist=38.4 cm`, `battery=7775 mV` | `evidence-20261208/run2056_final.jpg` |
| 문 선분 위 3×3×3 cm 블록 배치 | `place-door-ras2-20261208-212114` | **성공** (`placed_on_door_line`, exit 0) | 정렬 `yaw_err=+0.84°`, `lat=+1.04 cm`, `dist=49.82 cm` → `n_fwd=11`, `base_pan=1543`, `drop_fk=(r=15.21 cm, hf=1.70 cm)` | `evidence-20261208/pre_place_align25.jpg`, `evidence-20261208/post_place_verify.jpg` |

---

## 3. 실행 예시 (`ras2`)

```bash
# 오른쪽 문 선분 정렬 + 3x3x3cm 상자 문 선분 배치 + 후진 검증 촬영
python3 experiments/2026-11-12-green-wall/track_door_segment.py \
  ~/ras2-right-door-20261206/place-door-ras2-$(date +%Y%m%d-%H%M%S) \
  --rig ras2 \
  --runtime ~/MasterPi/tools/ras2-solo-a873ec8b69dd000e \
  --ras2-optics ~/MasterPi/tools/red_block_20261112 \
  --direction right \
  --stop-distance-cm 44.0 \
  --prepare-camera \
  --move \
  --place-on-door-line
```
