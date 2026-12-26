# yax_twin — 우리 차량용 F1TENTH 시뮬레이터

기본 차량은 2.750 kg, 휠베이스 0.320 m, 전폭 0.280 m다. 실차 기록은 [저장소 안내](../README.md)를 참고한다.
`load_car()`는 기본으로 [1호차 모델](yax_twin/config/car1.yaml)을 읽는다. [SysID 절차](../jetson/SYSID.md)로 이 모델을 갱신할 수 있다. 기존 모델은 `YAX_CAR=car` 또는 `load_car('car')`로 선택한다. 함수 인자가 환경변수보다 우선한다. 아래 원본 실험 수치는 mlcs_mpc 차량(모캡 토픽 `/car/pose`)의 기록이다.

실차 HyperMPC 스택(`jjujjujjuny/mlcs_mpc` @ `3548bcc`)에서 **차량 ODE·동정 파라미터·MPC 정식화**만 뽑아 ROS 없이 돌게 만든 패키지.
목적: 트윈에서 teacher(MPC / RL)를 만들고 → teacher 주행 데이터로 E2E student 학습.

```bash
pip install numpy scipy pyyaml casadi gymnasium matplotlib pytest
python3 -m pytest -q tests
python3 examples/collect_teacher.py --track o_track --laps 2 --exec-noise 0.1 --domain-rand --out data/teacher.npz
python3 examples/run_mpc_lap.py --track o_track --out lap.png
```

## MPC 주행 화면

아래 명령은 `yax_twin/`에서 실행한다. 기본 설정은 `car1`, O자 트랙, 목표 속도 상한 2 m/s, 주기 33 ms, 예측 40스텝(1.32초)이다. `--fixed-start`는 s=0, 종방향 속도 0.5 m/s에서 출발한다. 생략하면 시작 위치와 속도를 무작위로 정한다.

```bash
# 수집 중 화면을 보고 NPZ와 독립 실행 HTML을 함께 저장
python examples/collect_teacher.py --fixed-start --out data/lap.npz --live

# 화면 없이 여러 에피소드 수집
python examples/collect_teacher.py --episodes 3 --seed 7 --domain-rand --exec-noise 0.03 --out data/train.npz

# 기존 v2 NPZ로 HTML 다시 만들기
python examples/replay_teacher.py data/train.npz --open
```

- `--live`는 첫 스텝을 계산한 뒤 이 컴퓨터의 임시 주소에서 브라우저로 진행 상황을 보낸다. `--no-browser`로 자동 열기를 끌 수 있다. 수집이 끝나면 서버가 종료되고 화면은 재생 모드로 전환된다. 종료 후에는 저장한 HTML을 연다.
- `--html data/lap.html`만 지정하면 수집이 끝날 때 HTML을 만든다. `--live`와 `--html`을 모두 생략하면 NPZ만 저장한다. 같은 출력 경로로 다시 실행하면 기존 결과가 교체된다.
- MPC 계산 속도에 따라 화면이 느리게 갱신될 수 있다. 재생 모드의 1×는 시뮬레이션 시간 기준이다. 일시정지는 화면에만 적용된다. 수집 중에는 **최신**으로 돌아갈 수 있다.
- Space로 재생과 정지를 전환하고 ← → 키로 한 스텝씩 이동한다. Home / End로 처음과 마지막 관측을 선택한다. 그래프나 타임라인을 클릭하거나 오른쪽 위에서 에피소드를 바꿀 수 있다.
- 하늘색은 선택 시점에 계산한 MPC 계획, 주황색 점선은 같은 시점 이후 시뮬레이터가 재계획하며 진행한 결과다. 초록색은 이전 궤적이다. 범례로 각 표시를 켜고 끈다. LiDAR는 화면에 4개당 1개만 표시하고 로그에는 1,081개 모두 저장한다.
- 미래 위치 오차는 같은 시점의 예측과 실제 시뮬레이션 무게중심 사이의 거리다. 막대 전체 길이는 30 cm이며 숫자는 제한하지 않는다. 아직 관측하지 못했거나 에피소드가 종료돼 유효한 결과가 없는 시점은 `—`로 표시한다.
- `--track`, `--laps`, `--N`, `--v-max`로 실험 조건을 바꾼다. `--max-steps`는 에피소드마다 적용한다. 기본 제한은 60초와 속도 상한으로 목표 거리를 주행하는 시간의 5배 중 큰 값이다. 수집 결과는 전체 에피소드가 끝난 후 저장하므로 큰 실험은 파일을 나눠 실행한다.

[학습 로그 필드와 GRU 분석 예제](PROBES.md)에서 행동 모방 데이터와 사후 분석용 정답을 꺼내는 법을 설명한다.

## 랜덤 맵

`yax_twin/`에서 실행한다. 맵 파일에는 물리 벽, 돌출부, 장애물 다각형, MPC 통로와 시작 가능한 위치가 함께 들어간다.

```bash
# 수집 전에 지도를 확인한다. data/maps/index.html에서 미리보기와 확대가 가능하다.
python examples/generate_maps.py --seed 6 --count 18 --out data/maps

# 골라 둔 맵으로 주행하고 라벨을 저장한다.
python examples/collect_teacher.py --track data/maps/map_000008.npz --fixed-start --N 30 --v-max 1.8 --live --out data/random/lap_8.npz

# 같은 시드로 직접 생성하면서 주행할 수도 있다.
python examples/collect_teacher.py --track random --map-seed 8 --fixed-start --N 30 --v-max 1.8 --out data/random/direct.npz

# 맵마다 두 에피소드를 모아 총 10개 NPZ로 저장한다. 먼저 --max-steps 10으로 실행을 확인해도 좋다.
python examples/collect_teacher.py --track random --map-seed 100 --maps 10 --episodes 2 --out data/train/lap.npz
```

| 옵션 | 의미 |
|---|---|
| `--shape` | `random`(기본), `oval`, `kidney`, `chicane`, `stadium`(긴 직선), `triangle`, `lobe` |
| `--roughness` | 좌우 벽의 불규칙도 0~2. 기본 1. 0에서도 돌출부는 별도로 생성한다 |
| `--protrusions` | 비대칭 경사면을 가진 돌출부 수. 기본 3~5개 |
| `--obstacles` | 박스, 원통형 물체, 정차 차량, 방호벽 모양의 정적 장애물 수. 기본 1~3개 |
| `--no-preview` | 맵 파일 생성 시 HTML 생략. 맵을 많이 만들 때 사용 |

생성 옵션은 `generate_maps.py`와 수집기의 `--track random`에서 공통으로 쓴다. 장애물과 돌출부는 각각 0~12개 범위에서 지정한다. 너무 조밀해서 배치할 수 없으면 오류가 난다. 벽만 비교하려면 `--obstacles 0`을 쓴다. 같은 시드와 계열에 `--roughness 0 --protrusions 0 --obstacles 0`을 적용하면 단순한 트랙을 만들 수 있다. 생성 과정에서 배치가 거절되면 기준선도 다시 뽑을 수 있으므로 대응 실험은 저장된 기준선도 확인한다.

맵 생성기의 `--seed`는 수집기의 `--map-seed`에 대응한다. 수집기의 `--seed`는 센서 잡음과 차량 초기화 등에 쓴다. `--map-seed`를 생략하면 `--seed`를 맵에도 쓴다. `--episodes`는 같은 맵을 반복하며 `--maps`는 시드를 하나씩 늘려 새 맵을 만든다. 여러 맵을 모을 때는 출력 이름에 시드가 붙는다(예: `lap_000100.npz`). `--html`에도 같은 규칙을 적용한다. `--live`는 한 맵에서만 사용한다.

**장애물과 주행 가능 영역**

LiDAR와 충돌 검사는 실제 벽과 물체 외곽선을 공유한다. 생성된 맵에서는 매 스텝 끝에 차량 방향과 전후 오버행을 포함한 직사각형으로 접촉을 검사한다. 기존 CSV 맵에서는 이전의 중심점 기준 판정을 유지한다. MPC는 각 장애물의 위치에 따라 미리 정한 한쪽으로 통과한다. 리플레이의 **MPC 통로**는 차량 여유 폭을 빼기 전 경계다. 생성기는 곡률과 비인접 구간의 간격을 제한하고 통로 폭이 0.48 m 미만인 배치를 다시 만든다. 모든 속도에서 완주가 보장되지는 않는다. 충돌·풀이 실패는 `end_reason`과 `valid`를 확인한다. 동적 차량과 추월 판단은 이 생성기에 포함하지 않는다.

맵별 훈련·검증 분할과 라벨 예제는 [CNN 분석용 로그](MAP_LABELS.md)를 참고한다.

## 구성

| 파일 | 내용 |
|---|---|
| `yax_twin/config/car1.yaml` | 기본 모델. 1호차 실측 제원과 모션캡처 주행 기록으로 추정한 동역학·조향·구동 응답 |
| `yax_twin/config/car.yaml` | 동정 및 비교용 기준 모델. 1호차 제원과 mlcs_mpc 차량의 동역학 |
| `yax_twin/dynamics.py` | ODE. numpy·CasADi 공용 한 식. 9상태 Frenet(OCP와 동일) / 8상태 전역 좌표 |
| `yax_twin/sim.py` | `Plant` — RK4 16 하위스텝. `actuator='mpc'`(MPC의 1차 지연 모델) / `'measured'`(선택한 차량 설정의 조향 및 구동 응답) |
| `yax_twin/mpc/formulation.py` | OCP 비용·정규항·제약 (CasADi 식, 솔버 무관) |
| `yax_twin/mpc/ipopt_mpc.py` | 위 식을 IPOPT로 푸는 참조 MPC (teacher / 데이터 생성용, 스텝당 ~0.35 s) |
| `yax_twin/env.py` | Gymnasium `YaxRace-v0`. 관측 `state`(teacher) / `lidar`(student) / `both`, 도메인 랜덤화 |
| `yax_twin/lidar.py` | 트랙 벽 레이캐스트, UST-10LX (270°, 1081빔, CoG 앞 0.11384 m) |
| `yax_twin/track.py` | 트랙 + Frenet 변환 (`hmpc_core.Track` 그대로) |
| `yax_twin/hyper.py`, `hyper/*.npz` | HyperPM 시변 파라미터 네트워크 (numpy 추론, 원본 그대로) |
| `tracks/` | o_track(연구실 O자), s_track, 1108_7_track_mocap(로비), comp1_track(대회장), biglab |
| `docs/` | 서보 계단·젯슨 타이밍 실측 원본 |

## 모델

상태 `x = [s, n, μ, vx, vy, r, friction, ws, δ]` (무게중심, ws = 바퀴 **선속도** m/s), 입력 `u = [ws_ref, δ_ref]`.

```
Frenet     ṡ = (vx cosμ − vy sinμ)/(1 − nκ),  ṅ = vx sinμ + vy cosμ,  μ̇ = r − κṡ
몸체       v̇x = (Fxr + Fxf cosδ − Fyf sinδ − F_drag)/m + vy r
           v̇y = (Fxf sinδ + Fyr + Fyf cosδ)/m − vx r
           ṙ  = ((Fxf sinδ + Fyf cosδ) lf − Fyr lr)/I_z
항력       F_drag = Cd0 sgn(vx) + Cd1 vx + Cd2 vx²
슬립       α_f = atan((vy + lf r)/vx) − δ,   α_r = atan((vy − lf r)/vx) ★저자 식(lf), rear_slip_fix로 변경
           κ_f = (ws − v_f)/v_f,  v_f = vx cosδ + (vy + lr r) sinδ,   κ_r = (ws − vx)/vx
타이어     결합 슬립 Pacejka (Sx_p, Alpha_p, B, C, D, E 앞/뒤 각 10개),  F = Fz·friction·f(α, κ)
           Fz_f = m g lr/L,  Fz_r = m g lf/L
액추에이터 ẇs = (ws_ref − ws)/τ_ws,  δ̇ = (δ_ref − δ)/τ_δ        (MPC: τ_δ 0.13, τ_ws 0.15 — VESC 11-30)
```

저자 `casadi_car_model_naive.py`와 같은 식이다. 바뀐 점은 질량을 하드코딩 5.1 대신 인자로 받는 것(실차 코드의 `scale_for_mass`와 수학적으로 같음)과 `sqrt(·+1e-12)` 가드 두 가지다.

## MPC 정식화 (실차 `hmpc.yaml` 설정)

```
ℓ   = −s + q_β(β_kin − β_dyn)² + q_n n² + q_μ μ² + q_slip(ws − vx)²      ← 진행 + 정규항
        + q_speed(ws_ref − ws)² + q_δ(δ_ref − δ)²                        ← 명령 변화 정규항
ℓ_N = q_e(−s + q_β(…)² + q_n n² + q_μ μ² + q_slip(…)² + q_μe μ²)
β_kin = atan(δ·lr/L), β_dyn = atan(vy/vx)
q_n 0.02, q_μ 0.002, q_μe 5, q_β 1, q_slip 0.1, q_speed 2, q_δ 3 (저자 2)
제약: 0.01 ≤ ws_ref ≤ v_max, |δ_ref| ≤ 0.378,  −6·τ_ws ≤ ws_ref − ws (바퀴 감속 ≤ 6 m/s²),  n_lo(s) ≤ n ≤ n_hi(s) (벽 − wall_margin, L1 슬랙 1000)
N 60, dt 0.033, 구간당 RK4 4회, vx·ws ≥ 0.25 (v_floor)
```

실시간(acados SQP-RTI) 버전은 원본 `hypermpc/offline_ocp.py`에 있다. 이 패키지에는 같은 식의 IPOPT 판만 들어 있다.

## 알아둘 것 (sim2real 갭)

- **저속(vx < 0.6)은 운동학 모델과 섞는다.** 저자 슬립 식은 vx → 0에서 강성이 발산해서, 출발과 정지를 돌리기 위해 넣은 장치다. 동정한 값이 아니다.
- 동정 파라미터는 **조합으로만** 맞다. I_z 0.144는 추정치 0.089와 다르다.
- 실차 관찰 중 트윈에 없는 것: 대회장 바닥 조향 배율 ×1.1~2.2(`steer_gain`, 랜덤화에 포함), KF 속도 지연 80~90 ms, 젯슨 풀이 지연 24 ms.
- 라이다는 벽 기하만 맞춘다. 반사, 상대 차, 경기장 밖 물체는 없다.
- 확인한 것: numpy와 CasADi가 같은 값을 냄, 정지 출발 랩, gymnasium `check_env` 통과, 참조 MPC가 O자 트랙 v2.0에서 랩 6.4 s(실차 플라잉 랩 5.94~6.01 s), 도메인 랜덤화와 실행 노이즈를 켠 teacher 수집에서 충돌 0.
- **원본과 값 대조(`tests/test_equivalence.py`)는 아직 안 돌렸다.** `HYPERMPC_CODE=…/hypermpc_code MLCS_MPC=…/mlcs_mpc pytest tests/test_equivalence.py`로 돌릴 수 있다.

## RL 예 (미검증 스니펫)

```python
from stable_baselines3 import PPO
from yax_twin.env import YaxRaceEnv
env = YaxRaceEnv(track='comp1_track', obs='state', v_max=3.0, domain_rand=True)
PPO('MlpPolicy', env).learn(2_000_000)
```

HyperMPC 저자 코드(github.com/hyper-mpc/hypermpc_code)에는 라이선스 파일이 없다. 그래서 식만 다시 적었고 파일은 복사하지 않았다.
