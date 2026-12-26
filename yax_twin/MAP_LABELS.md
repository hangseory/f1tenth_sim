# CNN이 인식한 트랙 모양 확인하기

MPC 주행 로그의 `cnn_*` 필드는 현재 제어를 적용하기 직전의 LiDAR 스캔과 짝을 이룬다. [행동 모방 학습](PROBES.md)에서는 이전과 같이 센서 관측만 입력하고 `u`만 정답으로 쓴다. 아래 필드는 학습을 마친 CNN을 고정한 후에 분석에 사용한다.

## 맵 복원과 데이터 분할

맵 파일과 새 주행 로그 모두 아래 정보를 포함한다. `Track.load('data/random/lap_8.npz')`로 로그를 읽으면 생성 코드를 다시 실행하지 않고도 같은 트랙을 복원할 수 있다. CNN 정답은 주행 로그에만 있다.

| 필드 | 의미 |
|---|---|
| `map_id`, `map_seed` | 형상 기반 ID와 생성 시드. 기존 CSV 트랙은 시드 −1 |
| `map_info_json` | 생성기 버전, 계열, 시계 방향 여부, 생성 옵션, 장애물 종류·위치·우회 방향과 돌출부 목록. CSV 트랙은 JSON null |
| `track_s/x/y/heading/kappa` | `track_s`, `track_x` 등 각 배열에 기록한 기준선의 누적 거리, 전역 좌표, 진행 방향, 곡률 |
| `track_w_left`, `track_w_right`, `track_bumps` | 물리 벽 폭과 좌우 돌출 깊이(m) |
| `obstacle_xy`, `obstacle_offsets` | 전역 꼭짓점 배열과 인덱스 경계. 물체 i의 좌표는 `xy[offsets[i]:offsets[i+1]]` |
| `track_plan_left`, `track_plan_right`, `track_start_s` | 우회용 가상 통로와 무작위 초기화에 쓸 수 있는 시작점 |

같은 `map_id`를 가진 모든 주행을 같은 분할에 둔다. 벽이나 장애물만 바꾼 파생 맵은 ID가 달라지므로 기준선이 같은 경우도 묶는다. 새로운 코너 형태에 대한 일반화는 트랙 계열 전체를 제외한 별도 평가로 확인할 수 있다.

## 지도 형상

`cnn_geometry[T, D, F]`는 각 행에서 기준선상의 현재 위치와 그 앞의 형상을 담는다. `cnn_lookahead_m`의 D개 거리는 0, 0.25, 0.5, 1, 1.5, 2, 3 m다. 닫힌 트랙의 끝을 지나면 시작점으로 이어진다. 이 값은 시야 밖이나 장애물 뒤를 포함하는 지도 정답이다.

| `cnn_geometry_names`의 열 | 의미 |
|---|---|
| `kappa`, `heading_rel` | 기준선 곡률(1/m)과 현재 차체 대비 기준선 방향(rad). 좌회전이 양수 |
| `w_left`, `w_right`, `width` | 기준선에서 물리 벽까지의 좌우 폭과 둘의 합(m). 독립 장애물이나 MPC의 주행 여유는 차감하지 않는다 |
| `left_slope`, `right_slope` | 진행 방향으로 본 벽 선분과 해당 기준선 선분의 각도 차(rad). 기준선보다 왼쪽으로 꺾이면 양수 |
| `bump_left`, `bump_right` | 생성기가 벽을 국부적으로 안쪽으로 밀어 넣은 깊이(m). 기존 CSV 트랙에는 생성 이력이 없어 0으로 기록 |
| `asymmetry` | 양쪽 벽 중점의 기준선 대비 횡방향 편차(m). 왼쪽이 양수 |

## 실제 센서 시야 안의 정답

| 필드 | 의미 |
|---|---|
| `cnn_hit[T, 빔 수]` | 잡음 추가 전 각 빔에서 처음 보인 대상. 0은 미검출, 1은 왼쪽 벽, 2는 오른쪽 벽, 3+i는 장애물 i. 코드 이름은 `cnn_hit_codes`에서 확인 |
| `cnn_forward_m[T]` | 0°에 가장 가까운 빔의 잡음 없는 거리(m). 범위 밖이나 미검출이면 NaN |
| `cnn_obstacle_visible[T]`, `cnn_obstacle_id[T]` | 장애물 탐지 여부와 가장 짧은 장애물 반사 거리에 해당하는 인덱스. 미검출이면 거짓과 −1 |
| `cnn_obstacle_range_m[T]` | LiDAR에서 해당 장애물 표면까지의 최소 빔 거리(m) |
| `cnn_obstacle_xy[T, 2]` | 현재 차량 무게중심 기준 해당 장애물의 면적 중심 위치(m). 전방 +x, 좌측 +y. 거리와 위치는 미검출 시 NaN |

## 분석 예제

```python
import numpy as np

with np.load('data/random/lap_8.npz', allow_pickle=False) as d:
    rows = np.flatnonzero(d['valid'])
    cols = d['cnn_geometry_names'].tolist()
    g = d['cnn_geometry'][rows]
    here = g[:, 0, cols.index('width')]
    ahead = g[:, d['cnn_lookahead_m'] == 1., cols.index('kappa')].ravel()
    visible = d['cnn_obstacle_visible'][rows]
    target_xy = d['cnn_obstacle_xy'][rows][visible]
```

같은 행의 CNN 특징에서 현재 폭과 1 m 앞 곡률을 각각 선형 회귀로 복원해 본다. 장애물 위치는 탐지된 행에서만 평가하고, 탐지 여부는 미검출 행까지 포함해 분류한다. 특징과 정답을 연결할 때 `run_id`, `ep`, `step`을 함께 사용한다. 같은 `map_id`를 가진 주행은 학습과 평가 중 한쪽에만 포함한다. 장애물 배치만 바꾼 파생 맵도 가능한 한 같은 분할에 묶어야 새 트랙의 형상을 인식하는 능력을 확인할 수 있다.
