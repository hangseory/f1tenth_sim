"""python examples/replay_teacher.py data/lap.npz [--out data/lap.html] [--open]"""
import argparse
from pathlib import Path
import sys
import webbrowser

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yax_twin.viewer import save_replay  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description='저장된 MPC 로그로 오프라인 리플레이 생성')
    parser.add_argument('log', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--open', action='store_true', help='생성한 HTML을 기본 브라우저로 열기')
    args = parser.parse_args()
    output = args.out or args.log.with_suffix('.html')
    try:
        with np.load(args.log, allow_pickle=False) as data:
            save_replay(data, args.log, output)
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.open:
        webbrowser.open(output.resolve().as_uri())


if __name__ == '__main__':
    main()
