# F1TENTH 시뮬레이션과 실차 SysID 기록

1호차(`car1`) 시스템 동정은 [SysID 절차](jetson/SYSID.md)를 따른다. 노트북 브라우저 제어판으로 진행한다.

젯슨에서 처음 이어서 작업한다면 [Codex 인수인계 및 장비 없이 하는 점검](jetson/HANDOFF.md)부터 시작한다.

시뮬레이터는 기본으로 [우리 1호차 모델](yax_twin/yax_twin/config/car1.yaml)을 사용한다. 젯슨 수집기와 동정 절차는 [기준 제원](yax_twin/yax_twin/config/car.yaml)을 읽는다.

젯슨은 기존 차량 구동 프로그램을 그대로 사용한다. 이 저장소의 수집기는 ROS 2 토픽을 구독해 CSV를 만들며 구동 명령, /odom, 위치 추정 TF를 발행하지 않는다. 모션캡처가 끊겨도 수집기가 차를 정지시키지 않는다. 정지 기능은 기존 구동 프로그램에서 확인한다.

[mlcs_mpc](https://github.com/jjujjujjuny/mlcs_mpc/tree/ac1e573fde413aa6df68d885ee5e867e7b07bda8)의 모션캡처 및 로깅 모듈을 [발췌·수정](jetson/mlcs/NOTICE.md)했다. 상대 팀 저장소를 따로 받을 필요가 없다. 이식 범위는 마커 보정, 추적 품질 검사, 속도 추정, 수동 주행 기록과 동정 전처리까지다. 실차 주행 제어와 HyperMPC 학습은 포함하지 않는다.

## 젯슨에서 처음 준비할 때

기존 ROS 2 Humble과 차량 워크스페이스를 source한 터미널에서 실행한다. 아래는 저장소가 홈 디렉터리에 있을 때의 예다. 첫 설치에는 `git clone https://github.com/hangseory/f1tenth_sim.git`을 사용한다.

```bash
cd ~/f1tenth_sim
git pull --ff-only origin main
python3 -m jetson doctor
python3 -m jetson demo
```

- `doctor`는 ROS 메시지 패키지와 설정을 확인한다. `vesc_msgs` 등이 없다면 기존 차량 워크스페이스의 install/setup.bash가 적용됐는지 확인한다. ROS_DOMAIN_ID와 ROS_LOCALHOST_ONLY도 기존 차량 노드와 동일해야 한다.
- `demo`는 ROS 없이 5초 가상 원선회를 재생해 좌표, 속도, 요레이트와 파일 처리를 검증한다. Python 3.10 이상과 NumPy, PyYAML, 전처리용 SciPy가 필요하다. Ubuntu에서 빠진 패키지는 `sudo apt install python3-numpy python3-yaml python3-scipy`로 설치한다. 수집에 CasADi, Gymnasium, acados는 필요 없다.
- 기존 구동 프로그램과 조이스틱을 켜고 `python3 -m jetson probe`로 5초간 수신 건수를 본다. 여기서 주행 노드를 추가 실행하지 않는다. 모션캡처가 없을 때 pose는 0건이어도 된다. cmd와 vesc가 없으면 종료 코드가 1이다. 기존 제어기가 명령을 보낼 때만 cmd가 수신된다.

| 기본 토픽 | 메시지 | 용도 |
|---|---|---|
| /car/pose | geometry_msgs/PoseStamped | NatNet 강체 위치와 시각 |
| /ackermann_cmd | ackermann_msgs/AckermannDriveStamped | mux에서 최종 선택한 명령 |
| /sensors/core | vesc_msgs/VescStateStamped | ERPM, 전류, 전압, 듀티 |
| /commands/servo/position | std_msgs/Float64 | 서보 지령. 바퀴 각도 실측값과 구분 |

`ros2 topic list -t`와 실제 토픽을 비교한다. 이름이 다르거나 마커를 보정할 때 아래처럼 [설정](jetson/site.yaml)을 한 번 복사해서 수정한다. site.local.yaml은 Git에서 제외되며 다음 pull 후에도 유지된다.

```bash
cp -n jetson/site.yaml jetson/site.local.yaml
nano jetson/site.local.yaml
```

## OptiTrack과 연결

이미 PoseStamped를 받는다면 드라이버를 다시 설치하거나 중복 실행하지 않는다. 없는 경우 Motive 버전을 먼저 확인한다. 아래 선택 설치는 인터넷에서 고정 버전의 [natnet_ros2](https://github.com/L2S-lab/natnet_ros2/tree/80fe282da1ecdd3ac7fc339544ba5b5f26329cd2)와 SDK를 받아 jetson/.natnet 아래에 별도 빌드한다. Git, wget, colcon, ROS 2 Humble 개발 환경이 필요하다.

```bash
# 연구실 Motive 2.3 / NatNet 3.1인 경우. 표준 SDK 설정이면 두 줄 모두 motive2 대신 standard 사용
bash jetson/build_natnet.sh motive2
source jetson/.natnet/motive2/install/local_setup.bash
# 매 세션 수신 터미널에서 실행. 두 IP를 실제 Motive PC와 젯슨 주소로 교체
python3 -m jetson natnet 192.168.1.10 192.168.1.52
```

1. [연구실 연결 가이드](https://github.com/jjujjujjuny/mlcs_mpc/blob/ac1e573fde413aa6df68d885ee5e867e7b07bda8/docs/MOCAP_SETUP.md)를 참고해 Motive에서 강체 이름과 전방 축, 피벗, Unicast를 확인한다. 별도 터미널에서 `ros2 topic hz /car/pose`로 약 100 Hz가 들어오는지 확인한다. 강체 이름이 다르면 site.local.yaml의 pose도 바꾼다.
2. `python3 -m jetson calibrate straight`로 직진 보정을 하고 yaw_offset을 설정한다. `python3 -m jetson calibrate spin`으로 원선회 보정값을 확인한다. 각 모드는 20초간 측정한다. 결과가 자동 저장되지는 않는다.
3. **피벗에서 뒤축 중앙으로 가는 벡터**를 차체 전방 x, 왼쪽 y로 기록한다. 피벗이 정확히 앞축 중앙이면 offset_x는 −0.320 m, 뒤축 중앙이면 0 m다. 마커 지그와 LiDAR 위치는 별개다. 실측 확인 후 marker_verified를 true로 바꾼다.
4. `python3 -m jetson probe`로 입력을 확인한다. 수집기는 PoseStamped를 직접 처리하므로 별도 mlcs_mpc 브리지나 /mpc/state가 필요 없다.

## 실차 기록과 전처리

기존 수동 주행 프로그램과 NatNet 수신기를 켠 상태에서 아래를 실행한다. 먼저 짧은 시험 기록에서 유효 행 수가 증가하는지 확인한다. Ctrl+C로 기록을 마친다.

```bash
python3 -m jetson record
# 아래 경로를 종료 시 출력된 실제 파일 경로로 교체
python3 -m jetson prepare ~/f1tenth_sysid/drive_YYYYMMDD_HHMMSS_ffffff.csv
```

- 원본 CSV와 **같은 이름의 JSON**을 같이 보관한다. JSON에 해당 주행의 차량 치수, 마커 보정값, 기준점, 토픽, 환산값이 저장된다. 기본 기록 위치는 ~/f1tenth_sysid다. 실차 로그와 로컬 설정은 Git에 올리지 않는다.
- 원본의 x, y, yaw는 뒤축 기준이며 marker_*에는 피벗 원본이 남는다. pose마다 수신된 최신 명령과 센서값을 붙이며 수신 시각도 남긴다. 0.2초보다 오래된 값은 비운다. 하드웨어 동기화나 전송 지연 보상은 별도다.
- `prepare`는 불량 추적, 누락된 명령·ERPM, 50 ms 초과 공백을 경계로 구간을 분리한다. 10 ms 격자와 Savitzky–Golay 미분(31점, 2차)을 사용하며 양 끝 15개 표본을 제외한다. 뒤축 횡속도에 lr × 요레이트를 더해 무게중심 기준으로 변환한다. 결과는 같은 폴더의 *.cog.csv에 저장하며 기존 결과는 덮어쓰지 않는다.
- ws_mps는 우리 차의 ERPM 변환값을 확인한 경우에만 계산한다. erpm_per_mps와 erpm_offset은 기존 차의 VESC 설정에서 확인한다. cmd_steer는 명령이며 조향 맵과 시간 지연 동정은 추가로 필요하다. 출력은 동정용 관측값이며 학습 완료된 타이어 계수가 아니다.

## 시뮬레이터

[시뮬레이션 실행법](yax_twin/README.md) · [기본 차량 제원](yax_twin/yax_twin/config/car1.yaml)

### MPC 주행 화면과 학습 데이터

저장소 루트에서 시뮬레이션만 실행한다. ROS 2나 차량 연결은 필요 없다.

```bash
python -m pip install -r yax_twin/requirements.txt
python yax_twin/examples/collect_teacher.py --fixed-start --live --out yax_twin/data/lap.npz
```

첫 스텝을 계산하면 로컬 브라우저가 열린다. 수집이 끝나면 `yax_twin/data/lap.html`을 열어 재생할 수 있다. [화면 조작과 수집 옵션](yax_twin/README.md#mpc-주행-화면)과 [학습 입력·미래 분석 데이터 분리 방법](yax_twin/PROBES.md)을 참고한다.

### 랜덤 맵과 CNN 분석

```bash
python yax_twin/examples/generate_maps.py --seed 6 --count 18 --out yax_twin/data/maps
python yax_twin/examples/collect_teacher.py --track yax_twin/data/maps/map_000008.npz --fixed-start --N 30 --v-max 1.8 --live --out yax_twin/data/random/lap_8.npz
```

첫 명령으로 만든 `yax_twin/data/maps/index.html`에서 각 맵을 확대해 벽과 장애물을 확인할 수 있다. 두 번째 명령은 그중 시드 8에서 주행한다. [여러 맵 자동 수집](yax_twin/README.md#랜덤-맵) · [CNN 분석용 지도와 LiDAR 정답](yax_twin/MAP_LABELS.md)

### 차량 제원

| 항목 | 현재 값 |
|---|---|
| 휠베이스, 앞뒤 윤거 | 320 mm, 230 mm |
| 전장 × 전폭 × 전고 | 485 × 280 × 165 mm |
| 앞 / 뒤 오버행 | 110 / 55 mm (뒤는 역산) |
| 질량, lf / lr | 2.750 kg, 163.84 / 156.16 mm |
| UST-10LX | 뒤축에서 전방 270 mm, 중앙, 지면 높이 155 mm |
| 타이어 | 폭 43.18 mm, 외경 105 mm, 하중 반경 56 mm (재측정 필요) |

앞뒤 하중 측정 합계가 총질량보다 39 g 작아 비율로 무게중심을 추정했다. 마커·배터리 배치가 바뀌면 다시 측정한다.

`car1.yaml`은 1호차의 모션캡처 주행 기록으로 관성, 타이어 계수, 조향과 구동 응답 등을 추정한 모델이다. 마찰계수, MPC 가중치와 HyperPM 신경망은 기존 기준값을 유지한다. 기존 모델과 비교할 때는 `YAX_CAR=car`를 지정한다.

테스트는 저장소 루트에서 `python3 -m pytest -s -q jetson/tests yax_twin/tests`로 실행한다.
