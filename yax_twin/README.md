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
