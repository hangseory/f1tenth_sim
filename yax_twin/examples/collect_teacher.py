"""MPC 모방학습 NPZ와 선택한 경우 주행 리플레이 HTML을 만든다.

    python3 examples/collect_teacher.py --fixed-start --out data/lap.npz --live
    python3 examples/collect_teacher.py --episodes 5 --domain-rand --exec-noise 0.1

학생의 제어 정답은 u[valid]다. u_exec에는 실행 잡음과 제한이 반영된다.
미래 분석용 mpc_x, mpc_u, mpc_pose는 제어 모방 입력에 섞지 않는다.
"""
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yax_twin.teacher import collect, make_parser  # noqa: E402


def _save_log(out, data):
    # 압축 중 취소되거나 디스크가 꽉 차도 기존 로그를 잘라내지 않는다.
    with NamedTemporaryFile(dir=out.parent, suffix='.npz', delete=False) as f:
        temporary = Path(f.name)
    try:
        np.savez_compressed(temporary, **data)
        temporary.replace(out)
    finally:
        temporary.unlink(missing_ok=True)


def _one(args, parser):
    if not args.out.endswith('.npz'):
        args.out += '.npz'
    out = Path(args.out)
    if args.track != 'random' and Path(args.track).resolve() == out.resolve():
        parser.error('맵 파일과 로그 경로는 달라야 합니다.')
    out.parent.mkdir(parents=True, exist_ok=True)
    session = nullcontext()
    if args.live or args.html:
        from yax_twin.viewer import Viewer
        args.html = args.html or str(out.with_suffix('.html'))
        if Path(args.html).suffix.lower() != '.html' or Path(args.html).resolve() == out.resolve():
            parser.error('NPZ와 다른 .html 출력 파일을 지정하세요.')
        session = Viewer(args.out, args.html, args.live, open_browser=not args.no_browser, args=args)
    with session as viewer:
        try:
            data = collect(args, on_step=viewer.update if viewer else None)
        except ValueError as exc:
            parser.error(str(exc))
        _save_log(out, data)
        print(f"저장 {out} · {len(data['u'])} 샘플 · 유효 {data['valid'].sum()} · "
              f"풀이 실패 {(~data['ok']).sum()}")
        if viewer:
            viewer.finish(data)


def main():
    parser = make_parser()
    parser.add_argument('--maps', type=int, default=1, help='연속된 시드로 생성할 맵 수. 맵마다 파일을 따로 저장')
    args = parser.parse_args()
    if args.maps == 1:
        _one(args, parser)
        return
    if args.maps < 1 or args.track != 'random':
        parser.error('--maps는 --track random에서 사용하는 양수입니다.')
    if args.live:
        parser.error('실시간 화면은 한 맵씩 사용하세요. 여러 맵은 --html로 저장할 수 있습니다.')
    first = args.seed if args.map_seed is None else args.map_seed
    for i in range(args.maps):
        run = Namespace(**vars(args))
        run.map_seed = first + i
        run.seed = args.seed + i * args.episodes
        suffix = f'_{run.map_seed:06d}'
        stem = Path(args.out)
        run.out = str(stem.with_name(stem.stem + suffix + '.npz'))
        if args.html:
            page = Path(args.html)
            run.html = str(page.with_name(page.stem + suffix + '.html'))
        _one(run, parser)


if __name__ == '__main__':
    main()
