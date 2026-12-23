#!/usr/bin/env bash
# Optional, isolated NatNet build. Does not modify the car's workspace or mlcs_mpc.
set -eo pipefail
case "$1" in
    motive2|standard) mode="$1" ;;
    *) echo 'Usage: bash jetson/build_natnet.sh motive2|standard' >&2; exit 2 ;;
esac
source /opt/ros/humble/setup.bash
set -u
workspace="$(cd "$(dirname "$0")" && pwd)/.natnet/$mode"
rev=80fe282da1ecdd3ac7fc339544ba5b5f26329cd2
mkdir -p "$workspace/src"
cd "$workspace"
src=src/natnet_ros2
if [[ ! -d "$src" ]]; then
    git clone --no-checkout https://github.com/L2S-lab/natnet_ros2.git "$src"
    git -C "$src" checkout --detach "$rev"
fi
[[ "$(git -C "$src" rev-parse HEAD)" == "$rev" ]] || {
    echo 'Unexpected natnet_ros2 checkout. Check the local build directory.' >&2
    exit 1
}
if [[ "$mode" == motive2 ]]; then
    # Motive 2.3 / NatNet 3.1 only. Set the request before the SDK connects.
    python3 - "$src/src/natnet_ros2.cpp" <<'PY'
from pathlib import Path
import sys
path = Path(sys.argv[1])
source = path.read_text()
key = '    g_connectParams.localAddress = clientIP.c_str();'
patch = ''.join(f'\n    g_connectParams.BitstreamVersion[{i}] = {b};'
                for i, b in enumerate((3, 1, 0, 0)))
if source.count(key) != 1:
    raise SystemExit('Unsupported NatNet version')
if key + patch not in source:
    path.write_text(source.replace(key, key + patch))
PY
fi
colcon build --packages-select natnet_ros2 --symlink-install
echo "source \"$workspace/install/local_setup.bash\""
