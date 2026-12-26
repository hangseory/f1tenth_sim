# 행동 모방과 GRU 은닉 상태 분석

실험 가설은 **현재 제어만 학습한 GRU의 은닉 상태에서 MPC의 미래 계획을 복원할 수 있는가**이다. 수집기는 MPC와 시뮬레이터의 기록을 남긴다. GRU 학습과 은닉 상태 추출은 이후 단계다.

## 로그 읽기

```bash
python examples/collect_teacher.py --fixed-start --out data/lap.npz --html data/lap.html
```

한 행은 시각 t의 관측 → MPC 풀이 → 실행 → t+dt의 결과를 묶는다. `T`는 전체 행 수, `N`은 MPC 예측 스텝 수다. 저장된 각도는 rad, 거리는 m, 속도는 m/s다. 화면에서만 각도를 도 단위로 변환한다.

| 필드 | 해석 |
|---|---|
| `run_id`, `ep`, `step`, `t`, `dt` | 파일별 실행 ID, 0부터 시작하는 에피소드와 스텝 번호, 에피소드 안의 시뮬레이션 시각과 간격(s) |
| `lidar`, `lidar_angles`, `ws`, `r`, `delta` | 실행 전 거리 [T,1081], 빔 방향 [1081], 바퀴 선속도, 요레이트(rad/s), 실제 조향각. 실차의 서보 명령과 실제 조향각은 다를 수 있다 |
| `u`, `u_cmd`, `u_exec` | [T,2] 목표 바퀴 선속도와 조향각. 순서대로 MPC 정답, 서보 명령 단위로 변환한 값, 잡음과 제한을 적용한 시뮬레이터 입력 |
| `prev_u_exec`, `has_prev` | 직전 실행 명령과 존재 여부. 에피소드 첫 행은 0으로 채우고 거짓으로 표시 |
| `x`, `pose`, `state` | 실행 전 Frenet 상태 [T,9], 전역 무게중심 [X,Y,yaw], 벽 여유와 전방 곡률이 포함된 특권 관측 [T,19] |
| `mpc_x`, `mpc_pose` | [T,N+1,9], [T,N+1,3]. 원래 풀이의 0번은 최적화 시작 상태, k번은 t+k·dt의 예측. 저속에서는 solver가 시작 속도에 하한을 적용한다 |
| `mpc_u` | [T,N,2]. 현재 풀이가 제안한 제어 시퀀스. 첫 명령이 `u`이고 뒤의 명령은 다음 스텝에서 다시 계획할 수 있다 |
| `x_next`, `pose_next`, `progress_m` | 실행 직후 상태와 전역 위치, 출발점부터의 누적 진행 거리 |
| `slip_angle`, `ay` | 실행 전 차체 슬립각 atan2(vy,vx), 이번 전이로 계산한 평균 횡가속도 근사(m/s²). `ay`는 미래 정보다 |
| `ok`, `solver_status`, `solve_ms` | 풀이 성공 여부, solver 반환 상태, 계산에 걸린 실제 시간(ms) |
| `valid`, `collision`, `done`, `end_reason` | 학습 가능 여부, 시뮬레이터 충돌 판정, 에피소드 종료, 종료 사유 |
| `schema_version`, `args_json`, `car_json`, `randomization_json` | 버전 2, 실행 옵션, 기준 차량 설정, 에피소드별 파라미터 변동값. `track_*`에 재생용 트랙 형상을 함께 보관 |

`x_names`의 순서는 s, n, μ, vx, vy, r, friction, ws, δ다. `u_names`는 ws_ref, delta_ref다. `end_reason`이 `lap`이나 `max_steps`인 마지막 행은 유효하다. `collision`, `nonfinite`, `solver_failure` 행은 분석에서 제외한다. 풀이 실패나 비정상 계획에는 0 명령을 한 스텝 적용하고 종료한다. 이 경우 `u`는 디버그 값이나 NaN일 수 있다. `ok`만으로 학습 행을 고르지 않는다.

## 행동 모방

새 로그의 `cnn_*` 필드와 맵·우회 통로 메타데이터는 사후 분석에만 쓴다. [CNN 분석 예제](MAP_LABELS.md)에서 지도상의 기하 정보와 센서에 보인 대상의 차이를 설명한다.

`yax_twin/`에서 생성한 버전 2 NPZ를 한 파일씩 읽는다. 먼저 트랙이나 에피소드 단위로 학습용과 평가용을 나눈다. 인접한 프레임의 이력과 미래 구간이 겹치므로 행 단위로 무작위 분할하면 평가에 학습 정보가 섞인다.

```python
import numpy as np
from yax_twin.probes import history_indices, action_batch, future_targets

with np.load('data/lap.npz', allow_pickle=False) as f:
    data = dict(f)

idx = history_indices(data, length=16)
batch = action_batch(data, idx[:32])
print(batch['lidar'].shape, batch['motion'].shape, batch['u'].shape)
```

각 표본은 현재 시점까지 연속된 16개 관측으로 구성된다. `lidar`는 거리(m), `motion`은 바퀴 선속도(m/s)와 요레이트(rad/s)다. 두 함수에 모두 `previous_action=True`를 주면 각 관측 직전의 실행 명령 2개도 포함한다. 이때 이력 앞에 같은 에피소드의 유효 행이 하나 더 필요하다. 유효하지 않은 전이, 스텝 누락, 에피소드 경계를 넘는 이력은 제외한다.

학습 정답 `u`는 이력 마지막 시점에 MPC가 계산한 목표 바퀴 선속도(m/s)와 목표 실제 조향각(rad)이다. 실행 잡음이 섞일 수 있는 `u_exec`와 구분한다. `row`는 정렬용 원본 행 번호다. 네트워크에는 `lidar`, `motion`만 넣고 현재 제어 오차만 학습한다.

## 미래 정보 복원

학습된 모델을 고정하고 현재 관측을 처리한 직후의 은닉 상태를 저장한다. 모델 버전, `run_id`, `ep`, `step`을 함께 기록한다. 독립된 이력 단위로 학습했다면 평가에서도 이력마다 은닉 상태를 초기화한다. 연속 추론이라면 에피소드가 바뀌거나 이력이 끊길 때 초기화한다.

```python
# 기본 N=40일 때 0.33, 0.66, 0.99, 1.32초
steps = [10, 20, 30, 40]
targets = future_targets(data, steps)
rows = batch['row']
eligible = targets['mask'][rows]
print(np.array(steps) * data['dt'], eligible.sum(axis=0))
```

| 배열 | 의미 |
|---|---|
| `plan_xy`, `plan_vx` | 현재 시점의 MPC가 세운 계획 중 k스텝 뒤의 무게중심 위치와 종속도 |
| `actual_xy`, `actual_vx` | 이후 재계획과 실행 잡음까지 반영된 시뮬레이터의 결과. 현재 행에서 k−1행 뒤의 `pose_next`, `x_next`를 사용 |
| `plan_mask` | 현재 행과 해당 예측 시점의 계획이 유효한 경우 |
| `mask` | 계획과 실현값이 모두 유효한 경우. 비교는 이 교집합에서 수행 |

위치는 **현재 차체 기준** 전방 +x, 왼쪽 +y(m)로 변환한다. 배열 차원은 위치가 `[전체 행 수, 시점 수, 2]`, 종속도(m/s)와 마스크가 `[전체 행 수, 시점 수]`다. 완주나 스텝 제한으로 끝난 행의 전이 결과까지 포함한다. 충돌, 실패, 종료 등으로 비교할 수 없는 실현값은 NaN이다. 결측 구간을 0으로 채워 학습하지 않는다.

시점마다 별도의 선형 회귀로 은닉 상태에서 계획과 실현값을 각각 복원해 본다. 회귀 계수와 정규화는 학습용 데이터에서만 추정한다. 평가에서는 현재 센서만 쓰는 모델, GRU 직전 특징, 학습 전 GRU와 동일한 행에서 위치 오차(m)와 종속도 오차(m/s)를 비교한다. 복원 결과는 미래 정보가 표현에 담겼는지 보여준다. 그 정보가 실제 제어 결정에 쓰였는지는 은닉 상태 개입과 폐루프 주행으로 별도 검증해야 한다.
