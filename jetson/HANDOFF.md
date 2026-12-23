# 젯슨 Codex 인수인계

## 이번 작업의 목표

사용자는 기존 모듈형 자율주행에 쓰던 F1TENTH 차량의 젯슨을 켰다. 다음 실험에서 같은 연구실의 OptiTrack과 Motive를 사용하고 팀원이 연결을 도울 예정이다. **지금은 모션캡처 장비와 실주행 없이 데이터 수집을 준비한다.** 장비가 없어도 아래 점검을 끝까지 진행하고, 확인하지 못한 항목만 남긴다.

현재 저장소에는 MLCS에서 가져와 수정한 수집기와 시뮬레이터가 있다. 젯슨의 기존 `race.sh` 경로, 실제 토픽, ROS 환경은 아직 확인하지 않았다. 기존 차가 조이스틱, VESC, LiDAR, 맵핑을 담당한다. 이번 작업에는 SLAM, 맵 생성, 자율주행, MPC 학습이 필요 없다.

## 1. 환경과 기존 차량 코드 찾기

모든 `python3 -m jetson` 명령은 이 저장소의 루트에서 실행한다. 아래는 젯슨 Bash용이다.

```bash
cd "$(git rev-parse --show-toplevel)"
git status --short --branch
git log -1 --oneline
uname -m
cat /etc/os-release
python3 --version
command -v python3 ros2 colcon
ls -1 /opt/ros
df -h "$HOME"
find "$HOME" -maxdepth 5 -type f \( -name race.sh -o -path '*/install/setup.bash' -o -name vesc.yaml \) -print
```

1. 기존 차량의 실행 스크립트와 launch 파일을 **읽어서** 실제 워크스페이스, 드라이버, mux 출력, VESC 설정 파일, 토픽 remap을 찾는다. `race.sh`를 실행하거나 source하지 않는다. 경로를 찾지 못하면 홈 디렉터리의 워크스페이스와 설치된 ROS 패키지 경로를 확인한다.
2. 기존 차량 터미널과 동일한 ROS 환경을 현재 셸에서만 불러온다. Humble이면 `source /opt/ros/humble/setup.bash` 후 확인한 차량 워크스페이스의 `install/setup.bash`를 source한다. 셸이 바뀌면 다시 적용한다. `~/.bashrc`와 시스템 설정은 그대로 둔다.
3. `ROS_DISTRO`, `ROS_DOMAIN_ID`, `ROS_LOCALHOST_ONLY`, `RMW_IMPLEMENTATION`을 기존 실행 환경과 대조한다. 임의로 다른 팀의 값을 강제하지 않는다. 전체 환경 변수나 인증 정보를 출력하지 않는다.

## 2. 수집기 자체 점검

각 명령을 독립적으로 실행한다. 하나가 실패해도 나머지 결과를 확인한다.

```bash
python3 -m jetson doctor
python3 -m jetson demo
python3 -m pytest -q jetson/tests
```

- `doctor`는 ROS 메시지와 모듈 로드 여부를 확인한다. `vesc_msgs`가 없으면 기존 설치 경로와 Python 인터프리터부터 확인한다. `natnet_ros2` 미발견은 별도 항목으로 기록한다. doctor 성공만으로 드라이버가 설치됐다고 판단하지 않는다.
- `demo`는 ROS 없이 가상 원선회 500행을 임시로 기록하고 무게중심 변환을 검증한다. NumPy, PyYAML, SciPy가 필요하다. 시뮬레이터용 CasADi, Gymnasium, acados는 이 준비에 필요 없다.
- pytest가 설치돼 있으면 수집기 시험도 실행한다. 데스크톱에서 통과한 결과는 젯슨에서 재확인한다. 시스템 패키지를 바꾸기 전에 기존 환경으로 해결 가능한지 확인한다.

## 3. 토픽 매칭과 수신 점검

ROS 환경이 준비되면 아래 조회를 실행한다. 노드가 꺼져 있어도 설정 파일 대조와 오프라인 점검은 계속할 수 있다.

```bash
ros2 node list
ros2 topic list -t
ros2 pkg prefix vesc_msgs
ros2 pkg prefix natnet_ros2
python3 -m jetson probe
```

| 키 | 기본 토픽 | 필요한 메시지 | 확인할 점 |
|---|---|---|---|
| cmd | `/ackermann_cmd` | `ackermann_msgs/msg/AckermannDriveStamped` | 수동 조작도 통과하는 mux의 최종 출력 |
| vesc | `/sensors/core` | `vesc_msgs/msg/VescStateStamped` | ERPM, 전류, 전압 |
| servo | `/commands/servo/position` | `std_msgs/msg/Float64` | 서보 지령이며 실측 조향각과 구별 |
| pose | `/car/pose` | `geometry_msgs/msg/PoseStamped` | Motive 강체 이름에 따라 달라짐 |

- 후보별로 `ros2 topic info -v <토픽>`에서 발행 노드, 타입, QoS를 확인한다. 수동 입력이 지나가는 경로를 추적한다. 이름이 비슷하다는 이유로 `/drive`를 선택하지 않는다. 메시지 타입이 다르면 토픽 이름만 바꿔서는 연결되지 않는다.
- 설정 변경이 필요하면 `cp -n jetson/site.yaml jetson/site.local.yaml`로 최초 한 번만 복사하고, 확인된 값만 수정한다. 로컬 파일은 기본 파일 전체를 대체한다. 기존 파일이 있으면 먼저 읽고 보존한다.
- 실제로 로드되는 VESC 설정의 `speed_to_erpm_gain`과 `speed_to_erpm_offset`을 확인해 각각 `erpm_per_mps`, `erpm_offset`에 대응시킨다. 근거가 없으면 환산 계수는 `null`로 두고 ERPM 원본을 보존한다. 타이어 외경 105 mm와 하중 반경 56 mm가 일치하지 않아 외경으로 추정하지 않는다.
- 변경 후 doctor와 probe를 다시 실행한다. probe는 5초간 구독하며 cmd와 vesc가 모두 수신돼야 종료 코드가 0이다. 모션캡처 없이 pose 0건은 예상된다. 기존 노드가 꺼져 있거나 정지 중 명령을 보내지 않으면 해당 입력을 **미확인**으로 남긴다. 성공을 만들기 위해 테스트 주행 명령을 발행하지 않는다.

## 4. NatNet 준비와 현장에 남길 일

- 이미 설치된 드라이버나 외부 pose 공급 경로가 있는지 먼저 확인한다. 팀원에게서 Motive 버전을 확인한 경우에만 [README의 선택 빌드 절차](../README.md)를 따른다. Motive 2.3 / NatNet 3.1용은 `motive2`, 표준 SDK용은 `standard`다. 빌드 위치는 이 저장소의 `jetson/.natnet/` 아래다. 버전이 불명확하면 추측하지 않는다.
- 실제 서버와 연결할 때는 Motive PC와 젯슨의 IP, Unicast 설정, 강체 이름과 pose 주기를 확인한다. 예시 IP를 그대로 사용하지 않는다. 수집기가 PoseStamped를 직접 구독하므로 별도 MLCS 구동 스택이나 `/mpc/state`는 필요 없다.
- **현장 보정 전에는 `marker_verified: false`를 유지한다.** 마커 피벗에서 뒤축 중앙으로 가는 벡터가 필요하다. 앞축 중앙에 정확히 붙었다면 x는 −0.320 m다. 라이다 장착 위치를 넣지 않는다. 직진 및 원선회 보정, 실차 기록은 현장 단계다.
- 원본은 뒤축, `prepare` 출력은 무게중심 기준이다. 뒤축에서 무게중심까지 0.15616 m 보정은 이미 적용된다. CSV와 같은 이름의 JSON을 함께 보관한다. [차량 제원과 전체 실험 순서](../README.md)는 저장소에 정리돼 있다.

## 5. 사용자에게 남길 결과

한국어로 짧게 보고한다. 확인된 내용을 사용자가 다시 조사하게 하지 않는다.

1. ROS 버전과 실제 차량 워크스페이스, 기존 수동 구동 진입점, 이번에 수정한 파일
2. doctor·demo·pytest 결과와 probe의 네 토픽별 이름, 타입, 수신 건수
3. ERPM 환산값의 근거, NatNet 설치 상태, 모션캡처 없이 해결하지 못한 항목
4. 다음에 실행할 명령과 실험실에서 팀원과 확인할 사항
