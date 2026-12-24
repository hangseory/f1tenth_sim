#!/usr/bin/env bash
# SysID 제어판.  젯슨: ./jetson/panel.sh   노트북: ssh -t -L 8770:127.0.0.1:8770 jetson@<IP> f1tenth_sim/jetson/panel.sh
# tmux 안에서 돌기 때문에 SSH가 끊겨도 기록과 구동 상한이 유지된다. 다시 실행하면 이어진다.
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
run='source jetson/logs/env.local.sh && python3 -m jetson panel; echo; read -rp "종료됨. Enter를 누르면 닫힙니다 "'
exec tmux new-session -A -s sysid "bash -c '$run'"
