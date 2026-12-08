# ras1 초록 벽·점박이 바닥 DEV

2026-11-18 사용자 방향에 따른 시뮬레이션→실물 연결 범위와 최신 T01–T13 계약의
차이는 [Sim2Real 대응 기록](SIM2REAL.md)에 정리했다. 아래는11/12 실행 당시 기록이다.

사용자 요청(2026-11-12): 초록 벽, 회색 점박이 바닥. 바닥 점을 특징점으로
차체를 움직이며 벽을 인식하고 지도를 만들고, 터미널 실행 명령을 제공한다.

PR405 기반 작업 브랜치의 K/D와 명령 카메라 체인을 재사용하는 별도 DEV
색/접점 프런트엔드다. 기존 PR405 ego map 전체, 엄격한 수직 3-D 평면 검증기,
metric SLAM의 실물 성공을 승계하지 않는다. 초록색은 사용자가 지정한 벽의
후보이며, 실제 바닥이 바로 아래 보이는 접점만 투영한다. 바닥 Shi–Tomasi
특징점→전후 LK→RANSAC homography로 현재 바닥을 첫 관측에 정합한다.
추적 실패 시 누적 지도를 고정하고 다음 차체 명령을 내지 않는다.

카메라 자세는 기존 POSE_SEARCH(2000/740/2320/1320/1500)로 고정한다.
초기45프레임 노출 안정화 뒤, LK 전후 일치가 부족하면 ORB Hamming 상호 대응과
0.75 ratio로 같은24개/2.45px/공간분포 기하 관문을 다시 검사한다.
35의 전후100ms는 기존 하드웨어 실행 범위 안의 짧은 명령이며
명령을 실제 이동 거리로 환산하지 않는다. 기본은 정지 관측이고 --move가
명시된 경우에만 유한한 이동을 한다. 커널 actuator lease, SIGINT/HUP/TERM,
90초 호스트 watchdog, 각 펄스와 전체 finally 정지를 사용한다.

바닥 homography를 K로 분해해 영상 기반 회전·이동/카메라 높이를 얻고,
명목 카메라-차체 오프셋을 사용한 상대 차체 위치를 별도 표시한다.
수치 위치의 원점은 첫 명목 차체 위치(0,0)이고, 지도 화면은 현재 로봇을 항상
(0,0)·정면으로 두고 저장 접점/궤적을 반대로 옮긴다. 단위는 **카메라 높이**다.
카메라-차체 외부 파라미터·거리 축척·초록 물체의 수직 평면 여부는 미검증이다.
표시된 점은 관측한 초록/회색 접점이고 미관측 영역은 unknown이다.
HSV·연결 면적·분포 범위는 DEV 휴리스틱으로 명시하며 일반화 채택값이 아니다.
24 floor inliers와 2.45px reprojection은 기존 strict-wall 경로와 같다.

원본은 ras1 ~/green-wall-runs/<run>/에 보존하고, Mac에는 요약/대표 영상·그림만
회수한다. 새 대량 로컬 녹화는 Mac 여유7.6GiB로 하지 않는다.

공식 방법 참고:
- https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html
- https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html
- https://docs.opencv.org/4.x/dc/dc3/tutorial_py_matcher.html
- Malis & Vargas, Deeper understanding of the homography decomposition for
  vision-based control, INRIA RR-6303 (2007), https://hal.inria.fr/inria-00174036
- Campos et al., ORB-SLAM3 (2021), https://arxiv.org/abs/2007.11898
  (특징점·fisheye 모델 참고, 이 DEV를 ORB-SLAM3 실행으로 표현하지 않음).

실물 첫 전후6회는550–592 floor inliers와0.17–0.20px 중앙 재투영 오차를
얻었으나 nominal floor normal과 관측 방향이 약30deg 어긋나 pose는 전부 거부됐다.
fit_floor_normal.py는 그6개 DEV homography에서 공통 법선을 추정한다.
동수의 다른 법선 해가 있으면 거부하며, 새 촬영 전에 프로필을 고정한다.
이것은 RGB 기반 바닥 기울기 보정이며 렌즈 전체 재보정/미터 축척 확정이 아니다.

예: ras1에서 `python3 ~/green-wall-mapper-20261112/green_wall_mapper.py --move --pairs 3 --floor-profile ~/green-wall-mapper-20261112/floor-profile-dev-181359.json`.
overlay-map.avi는 정지 관측 순서의 3fps 요약이며 연속 실시간 영상이 아니다.
소스·시험·실제 이동/실패 결과는 summary.json으로 별도 기록한다.

## 새 고정 프로필 검증 결과

`91e2a8ed3394e68c13a29d87a1c54cb25a193102` / mapper SHA256
`7ade1ab0799c8a90743ba265530e6f1dc989e3a95e54f72068b78583d8383b50`
와 고정 floor-profile SHA256
`c7eee2314d66a4b6b27d652704ee8ad08535dedaf3209fc6bc9083e5e61d3862`로
새 실제 촬영 `ras1:/home/ras1/green-wall-runs/20261112-182136`을 실행했다.
전후 명령3쌍(6펄스),7정지 관측,6/6 floor homography 및 상대 pose 기하 관문을
통과하고 마지막 정지를 확인했다. inliers534–583, 중앙 재투영0.155–0.198px.
마지막 추정(+0.0154,-0.0248,+0.0445deg)은 카메라 높이 단위이며 외부 정답
위치/정확도/원점 복귀 오차를 측정한 값이 아니다.

전후 명령에 대해 이동은 주로 카메라 옆축에 나타났다. 실제 차체 축과 카메라
yaw/바퀴 명령축 정합은 미검증이며, 발행 명령에 맞춰 영상 추정을 강제 수정하지
않았다. 수직 벽 평면 검증도 여전히 false다. 과거 엄격한 벽 검증 성공을 승계하지
않고, 초록색/회색의 보이는 접점만 사용자 지정 목표 후보로 표시한다.

렌즈 역변환/기지 homography/기지 카메라 오프셋을 포함한 pose/법선 합의/추적 실패
동결/접점 구분의 시험6개가 ras1에서0.640초에 통과했다. 그 뒤 변경은 egocentric
화면 표시 및 저장된 overlay·pose 재생이다. 새 물리 실행으로 소급하지 않는다.
render_run.py는 저장7프레임/6pose만 재생했으며 추론을 다시 계산하지 않았다.

Linear HAN-36에 원인·실물 결과·한계와 대표 접점/지도/특징점 이미지를 기록했다.

## 머리 고정·벽에 접근/후퇴·설계 cm 지도 (사용자 후속 요청)

사용자는 실측 높이 대신 **모터값과 설계도**를 쓰라고 지정했다. 같은 팔 명령
2000/740/2320/1320/1500과 동결 기구 체인으로 계산한 카메라 높이는
23.0860865cm다. `wall_distance.py`는 이 높이로 RGB floor-motion과 벽 접점을
cm로 환산한다. 모터 속도나 명령 시간을 이동 거리로 환산하지 않는다.
독립적인 실제 cm 정확도 검증은 여전히 하지 않았으며 화면에도 design-scale로 표시한다.

`run_wall_distance.py`는 서보 쓰기를 전혀 하지 않고, 첫 짧은 차체 이동의
**관측 벽 거리 변화**로 어느 구동 패턴이 벽에서 멀어지는지 정한다. 이번에는
기존 API `left`가 후퇴, `right`가 접근으로 관측됐다. 이름으로 실제 방향을
가정하거나 전역 wheel map을 바꾸지 않는다. 첫 관측 normal fraction0.99945로
옆 이동이 아닌 벽 법선 방향 이동을 확인했다. 최대8 설계 cm 목표·유한 펄스,
특징점/접점/머리명령 일관성 검사·각 펄스/최종 정지·actuator lease를 유지한다.

고정 소스 `65e42db68891937c1ee4224c7a494e338f9ef0f8`, 실제 실행
`ras1:/home/ras1/wall-distance-runs/20261112-195538/`:

- 머리/팔 명령0회, 초기/최종 명령 자세 동일. 차체5펄스·6거리 관측·최종 정지.
- 카메라 기준 벽 거리 추정(cm): **17.563→19.993→22.776→20.400→18.299→17.353**.
  최대 증가5.213 설계 cm. 실제 물리 거리/원점 복귀 오차를 외부 정답으로 잰 값이 아니다.
- 40개 연속 RGB 원본(실제 시간 범위3.540초)과 명령 시작/정지 시각을 보존.
  render_distance.py는 실제 원본 시각 순서와 각 시점까지 얻은 측정 checkpoint만
  표시한다. 중간 pose 보간이나 가상의 움직임은 넣지 않았다. 원본 표시 영상은
  마지막 프레임 약0.5초 유지 포함4.08초, 별도3배 느린 재생본을 제공한다.
- 최초 실행은 checkpoint 경로 포맷 오류로 **차체0명령**에서 정지했다.
  수정 후 정지 촬영 smoke 통과, 같은 고정 소스로 위 실제 왕복을 수행했다.
- 관련 시험은 두 파일9개가 ras1에서0.775초에 통과했다. 거리 단위 변환,
  접점 이상치, 옆 이동 거부/관측 방향 선택을 포함한다.

결과·실패·raw 위치는 wall-distance-summary.json. 원본과 해시는 ras1에 보존하고
Mac에는 summary/대표 연속 영상/최종 그림만 회수했다.

다시 실행(ras1, 현재 고정 팔 자세가 일치할 때):
```sh
cd ~/green-wall-mapper-20261112
python3 run_wall_distance.py --floor-profile floor-profile-dev-181359.json --move --excursion-cm 5
```

## 실물 관측을 ActiveMapper에 연결

[릴리스의 ActiveMapper](https://github.com/cmkang131/UGRP-Multi-Robot-Collaboration-Project/blob/models-20261112-solo-pair-status-v1/harness/active_wall_mapping.py)는
영상에서 얻은 관측을 명령 기반 위치와 함께 지도에 넣는다. 이 실물 경로는 같은
`ActiveMapper`의 `visual_odometry_v1` 모드에 자기 카메라에서 얻은 상대 위치와
벽·바닥 관측을 공급한다. 지도 원점은 첫 카메라의 바닥 투영점이다.
왜곡 보정과 색 마스크, 점박이 바닥의 LK/ORB 대응, 바닥 호모그래피는 기존
ras1 `Mapper`를 사용한다. 원본 RGB 경로에서 접점 아래의 관측된 바닥 픽셀만
자유 공간 근거로 기록한다. 새 위치나 접점이 없으면 이전 위치와 지도를
유지한다. 이 지도 검증 실행기는 매 프레임 `hold`를 반환한다.

저장소 루트에서 원본 프레임이 있는 위치를 지정한다. 실행은 저장된
`result.json`, `frames.jsonl`, JPEG를 읽으며 프레임의 SHA-256을 확인한다.

```sh
python experiments/2026-11-12-green-wall/replay_active_map.py \
  ~/wall-distance-runs/20261112-195538 --output active-map.json
```

요약 `result.json`만 회수한 경우는 `--source checkpoints`로 영상에서 이미
산출된 카메라 위치와 벽 접점만 사용한다. 이 모드에는 바닥 픽셀이 들어 있지
않으므로 자유 공간을 추가하지 않는다. 출력에 프레임별 위치·갱신 여부와
셀별 관측 근거를 기록한다.

2026-11-18 확인 결과, 11/12 실물 기록
`wall-distance-runs/20261112-195538`의 저장 관측 6/6건이 지도에 반영됐다.
5cm 격자의 벽 후보 셀 6개에 총 350개 접점 표본이 들어갔다. 카메라 추정
전후 변위는 최대 5.23cm였고, 실물 환산은 설계 높이 23.086cm를 썼다.
입력 요약 SHA-256
`642701b57b901199d1743efc3c00e2470c8cb7da68b35a45e1967fb6b81e04b4`.
원본 JPEG 재처리는 ras1 SSH 연결 시간 초과로 미실행했다. RGB 경로의
왜곡 보정·벽/바닥 지도 갱신·해시 검증은 합성 입력으로 별도 확인했다.
이전 실물 결과의 거리 정확도와 수직 벽 확정은 여전히 미검증이다.

## 실물 관측을 현재 운반 실행층에 연결

현재 실행층의 운반 코드는 `harness/carry_nav_v1.py`의 `CarryNav`와
`harness/place_memory_v1.py`의 `PlaceMemory`를 쓴다. ras1의 정지 관측에서
이미 계산한 벽 접점과 상대 이동을 `Ras1PlaceObservations`가 첫 차체 기준으로
변환해 같은 `PlaceMemory`에 넣는다. 경기장 벽이 주어지지 않은 지역
경로에서는 `CarryNav`의 주변 장애물 조회가 이 기억의 벽 점을 읽는다.
출력의 `visual_pose`는 같은 지역 좌표계의 상대 위치다.

기록만 확인할 때는 위 재생기에 `--source checkpoints`를 넘긴다. 새 촬영에서
장소 기억도 함께 저장할 때는 저장소 루트에서 아래 명령을 쓴다.

```sh
python experiments/2026-11-12-green-wall/run_wall_distance.py \
  --floor-profile experiments/2026-11-12-green-wall/floor-profile-dev-181359.json \
  --place-memory
```

`result.json`의 `carry_place_observations`에 차체 기준 위치와 벽 점을 기록한다.
보관된 실물 관측 6/6건에서 장소 기억이 갱신돼 벽 점 6개가 남았다. 자동 테스트로
기존 `CarryNav`의 주변 장애물 조회가 같은 벽 기억을 읽는 것을 확인했다.
새 옵션의 실물 운반 주행과 카메라를 옮기는 동안의 관측은 미검증이다.

## ugrp1 실물 왕복 재생

ugrp1에서 현재 팔 명령 자세를 고정하고 후진·전진 60ms 펄스를 한 번씩
실행했다. 양쪽 펄스와 마지막 정지까지 제어기에 기록됐다. 서보 명령은 0회였다.

매끈한 바닥 기록에서는 벽 접점이 보였고, 이동 전후의 바닥 대응은 자세
갱신에 사용할 수 없었다. 점박이 바닥 기록에서는 왜곡을 보정한 뒤 바닥점을
고정 높이의 평면에 투영하고, 기준 프레임에서 평면 이동과 회전을 추정했다.
거리 변화나 회전이 현재 투영과 맞지 않거나 지지점이 부족하면 관측을
거부한다.

ugrp1에서 같은 영상을 다시 처리해 출발·후진·복귀 세 지점에서
`PlaceMemory`를 거쳐 `CarryNav`가 벽 점을 5개씩 읽는 것을 확인했다.
기기에 저장된 렌즈 보정값으로 얻은 카메라 기준 벽 거리는 설계 축척으로
22.97 → 23.46 → 23.04cm였다. 시작 좌표계에서 벽 위치가 변한 폭은
같은 축척으로 약 0.014cm였다. 이 수치는 영상 정합의 내부 일관성이며
실측 거리 오차를 재는 값은 아니다. 다른 렌즈 모델에서는 거리 수치가 달라졌다.
자율 운반과 외부 거리 기준을 이용한 보정은 검증 전이다.

```sh
python3 experiments/2026-11-12-green-wall/replay_ugrp1_fixed_floor.py <run-dir> <lens.json>
```

재생은 `result.json`과 정지 후 촬영한 JPEG의 해시를 확인한다. 렌즈
프로필에는 `model: opencv_pinhole`, `K`, `D`가 있어야 한다.
`--ras1-fisheye-candidate`는 두 모델을 비교하는 옵션이다.
이 명령은 기록을 읽기만 한다.

## ras1 문 탐색, 수직 정렬, 정지

`run_ras1_door_approach.py` 한 번으로 초록 벽 사이의 문을 찾고,
차체를 돌려 카메라 정면에 문을 넣은 뒤 위치·각도를 맞추고 문턱 앞에 선다.
문이 바로 보이지 않으면 초록 벽과 바닥이 만나는 선을 관측해
한쪽 방향을 정하고 벽과 약 31cm의 설계 간격을 유지하며 이동한다.
구간마다 차체를 멈추고 문과 다음 벽 구간을 다시 본다. 문을 찾으면
차체를 돌려 정면 정렬로 넘어간다. 벽 끝이나 장애물 때문에 다음 구간을
확인할 수 없으면 정지하며, 검색은 최대 16개 벽 이동 구간으로 제한한다.
차체 구동 중에는 카메라 좌우를 전방 명령값 1500으로 고정한다.
문 끝점이 화각에서 벗어나면 정지한 채 손목을 아래로 기울여 다시 본다.
차체 각도 오차 2도, 문 중심선 기준 좌우 오차 2.5cm, 거리 조건을
두 번의 새 정지 관측이 모두 충족해야 완료를 기록한다.

기존 MasterPi 구동기와 바닥 보정 파일이 있고 탐색 팔 자세가 기록된 ras1에서
저장소 루트 기준으로 실행한다.

```sh
python3 experiments/2026-11-12-green-wall/run_ras1_door_approach.py door-output \
  --runtime "$HOME/MasterPi/tools/.ugrp_versions/strict-wall-20261014" \
  --lens "$HOME/green-wall-mapper-20261112/floor-profile-dev-181359.json" \
  --stop-distance-cm 19.5 --move
```

`--stop-distance-cm`은 차체 중심에서 문턱까지의 설계 거리다. `--move`를
생략하면 현재 정면 영상만 분석한다. 문을 확인하지 못하거나 새 구간에
관측된 장애물이 있으면 정지하고 `result.json`에 사유를 기록한다.
동작 기록, 정지 관측 사진, 사진 해시와 추정 자세도 같은 폴더에 저장한다.
실제 거리와 각도는 외부 기준으로 측정하지 않았다.

2026-11-25에는 임의로 옮긴 ras1에서 오른쪽 출입구를 다시 찾아 차체를
돌리고, 정면 카메라로 접근 경로를 실행했다. 중간에 문 끝점이 화면을
벗어날 수 있는 경우와 실행 구간 제한에서 정지했고, 재관측으로 이어갔다.
마지막 정지에서 카메라와 기구학 기준 문턱까지 19.7cm, 차체 각도 오차
4.1도, 좌우 오차 1.1cm로 추정됐다. 관련 자동 테스트 4개가 통과했다.

2026-12-01 통합 실행기는 저장된 출입구 영상의 기존 4.1도 오차에서
차체 우회전을 선택했고, 출입구가 보이지 않는 저장 영상에서는 문을
검출하지 않았다. 모의 카메라·구동기에서 한 번의 실행으로 탐색, 회전,
중심선 정렬, 근거리 재관측, 두 번의 완료 확인까지 통과했다.
통합 코드로 실제 문 앞 2도 정지를 다시 검증하는 것은 남아 있다.

### ras2에서 실행

같은 실행기에 `--rig ras2`를 지정한다. ras2의 기존 red-block 도구에서
카메라 기하를 읽고, 기존 카메라 스트림과 ras2의 바퀴 방향을 사용한다.
설치된 제어기는 작업 잠금과 팔 자세 기록을 지원해야 한다.
출입구 탐색 모드의 바퀴 구동은 ras2 실물 검증에 맞춰 한 구간을 100ms로 제한한다.

```sh
python3 experiments/2026-11-12-green-wall/run_ras1_door_approach.py door-output-ras2 \
  --rig ras2 --runtime "$HOME/MasterPi/tools/ras2-solo-a873ec8b69dd000e" \
  --ras2-optics "$HOME/MasterPi/tools/red_block_20261112" --prepare-camera --move
```

### 벽을 따라 한 바퀴 주행

같은 실행기에 `--perimeter`를 지정한다. 먼저 차체를 벽과 평행하게
회전한 뒤, 벽을 오른쪽에 두고 전진한다. 두 초록 벽의 바닥선이 연결된
모서리를 확인하면 다음 벽 방향으로 차체를 돌린다. 전방 경로, 회전 여유,
또는 실제 이동을 확인하지 못하면 바퀴를 정지한다.

문은 같은 벽선 위에서 끝나는 초록 벽 두 구간 사이의 개구부로 정의한다.
양쪽 벽의 바닥선과 문설주를 여러 프레임에서 함께 확인한다. 바닥이나
문 너머의 색은 문을 분류하는 조건에 넣지 않는다. 한 바퀴 주행 모드에서는
확인한 개구부를 주행 기록에 남긴다.

전진 중에는 카메라를 오른쪽에 고정해 현재 따라가는 벽을 계속 본다.
전방 시야가 따로 필요하면 차체가 멈춘 상태에서 확인한 뒤 카메라를
오른쪽으로 되돌린다. 각 구동의 카메라 자세도 기록에 남긴다.

```bash
python3 experiments/2026-11-12-green-wall/run_ras1_door_approach.py perimeter-output-ras2 \
  --rig ras2 --runtime "$HOME/MasterPi/tools/ras2-solo-a873ec8b69dd000e" \
  --ras2-optics "$HOME/MasterPi/tools/red_block_20261112" --prepare-camera --perimeter --move
```

`--move`를 빼면 여러 카메라 방향의 벽 관측만 저장한다. `result.json`에는
주행과 정지 기록, 모서리 수, 바닥 특징점으로 추정한 경로가 남는다.
시작 위치와 방향으로 돌아온 경우에만 `perimeter_complete`를 기록한다.

### ugrp1에서 벽을 따라 주행

`--rig ugrp1`에는 ugrp1의 설치 렌즈 보정 JSON과 `masterpi_control.py`,
`camera_source.py`가 있는 런타임 경로를 지정한다. 아래 예시는 실물 재생 검증에
사용한 렌즈 프로파일을 쓴다. 카메라를 교체하거나 다시 보정했다면 해당 기기의
최신 프로파일을 지정한다. 전진에는 실물 바퀴 검증 결과에 맞춰 `forward`를 쓴다.
제어기와 카메라 읽기 코드는 [PR #733](https://github.com/cmkang131/UGRP-Multi-Robot-Collaboration-Project/pull/733)과 [PR #732](https://github.com/cmkang131/UGRP-Multi-Robot-Collaboration-Project/pull/732)의 런타임을 사용했다.

```bash
python3 experiments/2026-11-12-green-wall/run_ras1_door_approach.py perimeter-output-ugrp1 \
  --rig ugrp1 --runtime /path/to/runtime \
  --lens experiments/2026-11-12-green-wall/ugrp1-lens.json \
  --prepare-camera --perimeter --move
```

`--move` 없이 실행하면 차체를 멈춘 상태에서 벽 검출과 전방 시야를 확인한다.
`--prepare-camera`는 기기에 설치된 `MasterPi/tools/red_block/poses.py`의
자세 설정 순서를 사용한다.

2026-12-04 ugrp1 실물에서는 카메라와 바퀴 제어기가 응답했다. 다섯 방향의
정지 관측에서 주행에 필요한 초록 벽의 바닥선이 검출되지 않아 전진 명령 없이
정지했다. 이전 ugrp1 영상 재생에서 벽 검출과 전후 이동 방향을 확인했다.

### 방향을 지정해 문턱에 정렬

한 번의 명령으로 `front`, `back`, `left`, `right` 중 하나를 지정한다.
방향은 시작 자세를 기준으로 한다. 카메라를 돌려 초록 벽의 바닥선과
문 양 끝을 수집하고, 필요한 경우 바닥 특징점으로 회전을 확인하며
차체를 돌려 지정한 구역을 추가로 관측한다. 지도 좌표는 시작 자세의
앞 방향을 +X, 왼쪽을 +Y로 사용한다. 문 후보는 같은 벽선에 놓인
두 초록 벽의 끝이 여러 프레임과 관측에서 일치할 때 확정한다.
그늘에 든 초록 벽은 채도가 높은 어두운 초록 픽셀과 이어진 경계까지
따라가며, 초록색 근거가 없는 어두운 영역은 문설주로 사용하지 않는다.

ras1, ras2, ugrp1은 같은 실행기와 문 탐색 로직을 사용한다. 기기별 렌즈와
기구학 보정, 카메라 자세, 물리 바퀴 명령은 `--rig`에 맞춰 선택한다.

| 기기 | 필요한 보정 파일 |
| --- | --- |
| ras1 | `--lens`에 기기의 바닥 기준 보정 JSON |
| ras2 | `--ras2-optics`에 기기에 설치된 red-block 광학 보정 디렉터리 |
| ugrp1 | `--lens`에 기기의 렌즈 보정 JSON |

```bash
python3 experiments/2026-11-12-green-wall/run_ras1_door_approach.py right-door-ugrp1 \
  --rig ugrp1 --runtime /path/to/runtime \
  --lens experiments/2026-11-12-green-wall/ugrp1-lens.json \
  --prepare-camera --door-direction right --move
```

`--move`를 빼면 제자리에서 카메라만 움직여 관측한다. 차체가 회전해야
보이는 문까지 탐색하려면 `--move`를 지정한다. 주행에서는 선택한 문턱의
중점을 목표로 삼고, 차체를 벽선에 수직으로 맞춰 문을 향하게 한다.
`--move --search-only`를 함께 지정하면 제자리 회전으로 문을 찾고 정지한다.
`--recenter-search`를 추가하면 짧은 회전에서 차체 모서리 여유가
부족할 때만, 확인한 벽과의 간격을 늘리는 방향으로 짧게 이동한다.
오른쪽과 왼쪽 탐색 범위는 출발 자세의 정면부터 뒤까지 각각 180도다.
문 탐색 때는 손목을 올리고, 차체 이동 확인에 필요한 영상은 손목을 내려
찍는다. 문 찾기 모드에서는 좁은 개구부도 결과에 남긴다.
목표 오차 허용값은 벽선까지 약 2cm, 좌우 약 2.2cm, 방향 4도다.
거리는 렌즈와 카메라 장착 자세로 계산한 설계 축척이다.

탐색만 끝낸 뒤 차체를 옮기지 않았다면 같은 방향 명령과 함께
`--resume-search <탐색 결과>/result.json --move`를 지정한다. 코드가
저장된 문설주를 새 프레임에서 다시 확인하고 같은 문으로 정렬을 이어간다.
문턱 진입 여유가 확인되면 `on_doorway_line`을 기록한다. 좁은 문도
`selected_door`에 남기며, 폭이 차체의 회전 오차와 좌우 여유를 포함한
폭보다 작으면 기본 25cm 앞에서 정렬하고 `aligned_before_narrow_door`를
기록한다. `doorway_clearance`에 추정 폭, 필요한 폭, 정지 거리를 남긴다.

정확한 목표가 문턱선인 시험에는 `--door-direction right --require-doorway-line`
을 지정한다. 여유가 충분할 때 `--move`를 함께 주면 문턱 중앙에서
정렬한다. 폭이 부족하면 `doorway_line_blocked`와 검출한 문을 기록한다.
이 모드의 목표 거리는 0m다. `--resume-search`는 `--move` 없이도
저장된 문을 새 영상에서 재확인할 수 있다. `live_door_confirmed`는
이번 실행의 관측으로 문을 확인했다는 결과다.

`result.json`에 선택한 문, 시작 좌표계의 벽선, 이동 경로, 마지막 위치·각도
오차와 정지 사유를 기록한다. 비슷한 문 후보가 둘이거나 이동을 확인할
바닥 특징점이 부족하면 정지한다. 카메라로 확인할 수 있는 범위에서
벽과 장애물을 점검하며, 한 시야에서 문 양 끝을 함께 확인할 수 있도록
시야를 바꾼다. 모의 주행에서 네 방향 모두 문턱에 정렬했고 세 기기의
바퀴 방향 적용을 확인했다. 실물 문턱 도착 오차는 별도 검증이 필요하다.

카메라 시야를 바꿔 관측을 보완하는 방법은 능동 위치추정 연구를 참고했다.
문의 위치와 방향을 기하로 추정해 이동 목표를 갱신하는 방법은 문 자세
추정 연구를 참고했다. 이 실행기는 ugrp1의 카메라와 초록 벽의 바닥선을
사용한다. [Active Mobile Robot Localization](https://ijcai.org/proceedings/1997/194),
[Door Pose Estimation and Robot Positioning for Autonomous Door Opening](https://robotik.informatik.uni-wuerzburg.de/telematics/download/ARW2022_Door_Detection_Final.pdf).

`--prepare-camera`는 기존 탐색 자세로 팔과 카메라를 맞춘다.
`--move`를 빼면 바퀴를 멈추고 벽 또는 문을 관측한다. 작동 장비의 이름은
`--rig`와 일치해야 한다.

ras2에서 직전 구동 명령 이름을 차체 방향으로 해석하면 벽 쪽으로
전진하는 문제가 있었다. 벽 거리와 바닥 특징점으로 짧게 확인한 결과,
`left`는 벽에서 물러났고 `backward`는 오른쪽 횡이동을 만들었다.
ras2 설정은 실제 관측에 맞춰 이 명령을 대응시키며, 벽을 찾을 때
손목을 더 아래로 기울여 가까운 벽과 바닥 접점을 확인한다.
