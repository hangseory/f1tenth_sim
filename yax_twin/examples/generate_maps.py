"""재현 가능한 맵 NPZ 묶음과 브라우저에서 열 수 있는 형상 미리보기를 만든다."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yax_twin.random_map import from_args, map_arguments, map_fields  # noqa: E402
from yax_twin.viewer import map_scene, _json  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=0, help='시작 시드')
    parser.add_argument('--count', type=int, default=12)
    parser.add_argument('--out', type=Path, default=Path('data/maps'))
    parser.add_argument('--no-preview', action='store_true', help='대규모 생성 시 NPZ만 저장')
    map_arguments(parser)
    a = parser.parse_args()
    if a.seed < 0 or a.count < 1:
        parser.error('--seed는 0 이상, --count는 1 이상이어야 합니다.')
    a.out.mkdir(parents=True, exist_ok=True)
    preview = []
    for seed in range(a.seed, a.seed + a.count):
        try:
            track = from_args(a, seed)
        except ValueError as exc:
            parser.error(str(exc))
        data = map_fields(track)
        file = a.out / f'map_{seed:06d}.npz'
        np.savez_compressed(file, **data)
        if not a.no_preview:
            scene = map_scene(data, file)
            scene.update(shape=track.map_info['shape'], bumpsCount=len(track.map_info['protrusions']),
                         width=float(min(track.w_left + track.w_right)))
            preview.append(scene)
    print(f'맵 {a.count}개 저장 · 시드 {a.seed}~{seed} · {a.out.resolve()}')
    if preview:
        # 첫 화면에서 생성된 계열마다 한 맵씩 바로 비교할 수 있게 한다.
        first = {}
        for item in preview:
            first.setdefault(item['shape'], item['seed'])
        preview.sort(key=lambda item: item['seed'] != first[item['shape']])
        page = Path(__file__).with_name('maps.html').read_text(encoding='utf8')
        index = a.out / 'index.html'
        index.write_text(page.replace('/*MAPS*/', _json(preview)), encoding='utf8')
        print(f'미리보기 {index.resolve()}')


if __name__ == '__main__':
    main()
