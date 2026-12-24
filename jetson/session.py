"""Session metadata and offline processing. Does not import ROS or the MPC solver."""
import csv
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
CAR = HERE.parent / 'yax_twin/yax_twin/config/car.yaml'


def configuration():
    site_file = HERE / 'site.local.yaml'
    if not site_file.exists():
        site_file = HERE / 'site.yaml'
    site = yaml.safe_load(site_file.read_text(encoding='utf8'))
    car = yaml.safe_load(CAR.read_text(encoding='utf8'))
    g = car['geometry']
    if not math.isclose(g['lf'] + g['lr'], g['wheelbase']) or car['vehicle_params'][1] != g['lr']:
        raise ValueError('car.yaml 휠베이스, lf, lr 불일치')
    topics = site['topics']
    if set(topics) != {'pose', 'cmd', 'vesc', 'servo'} or len(set(topics.values())) != 4:
        raise ValueError('서로 다른 pose, cmd, vesc, servo 토픽이 필요합니다')
    marker = site['marker_to_rear']
    if set(marker) != {'offset_x', 'offset_y', 'yaw_offset'} or not all(map(math.isfinite, marker.values())):
        raise ValueError('마커 보정값을 확인하세요')
    gain = site['erpm_per_mps']
    if gain is not None and (not math.isfinite(gain) or gain == 0):
        raise ValueError('erpm_per_mps에는 0이 아닌 환산값 또는 null을 사용하세요')
    if not 0 < site['max_age_s'] < math.inf or not math.isfinite(site['erpm_offset']):
        raise ValueError('max_age_s 또는 erpm_offset 오류')
    return site, {key: car[key] for key in ('geometry', 'mass', 'lidar', 'wheels')}


def new_log(site, vehicle, demo=False, tag=None):
    folder = Path(site['output_dir']).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    prefix = 'demo' if demo else 'drive'
    path = folder / f'{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv'
    metadata = dict(schema=1, reference='rear', synthetic=demo, tag=tag, site=site, vehicle=vehicle)
    with path.with_suffix('.json').open('x', encoding='utf8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    return path


def segments(reader, names=('time', 'x', 'y', 'yaw', 'cmd_speed', 'cmd_steer', 'motor_rpm')):
    """Discard invalid poses or missing inputs. Never interpolate over a broken sequence."""
    buf = []
    for row in reader:
        try:
            values = [float(row[k]) for k in names]
            valid = row['valid'] == '1' and all(map(math.isfinite, values))
        except (ValueError, TypeError):
            valid = False
        if buf and (not valid or not 0 < values[0] - buf[-1][0] <= 0.05):
            yield np.asarray(buf).T
            buf = []
        if valid:
            buf.append(values)
    if buf:
        yield np.asarray(buf).T


def convert(segment, lr, gain, offset):
    """10 ms grid, SG derivative of rear pose, then rigid-body transfer to CoG."""
    from scipy.signal import savgol_filter
    t, x, y, yaw, cmd, steer, rpm = segment
    grid = np.arange(t[0], t[-1], 0.01)
    if len(grid) < 32:
        return

    def sg(a, deriv):
        return savgol_filter(np.interp(grid, t, a), 31, 2, deriv=deriv, delta=0.01)

    yaw = np.unwrap(yaw)
    sg_x, sg_y, phi = sg(x, 0), sg(y, 0), sg(yaw, 0)
    c, s = np.cos(phi), np.sin(phi)
    dx, dy, r = sg(x, 1), sg(y, 1), sg(yaw, 1)
    vx, vy = dx*c + dy*s, -dx*s + dy*c + lr*r
    # Commands are held between changes. Never interpolate a future setpoint backwards.
    ix = np.searchsorted(t, grid, side='right') - 1
    for i in range(15, len(grid) - 15):
        j = ix[i]
        ws = '' if gain is None else (rpm[j] - offset) / gain
        yield (grid[i], sg_x[i] + lr*c[i], sg_y[i] + lr*s[i], phi[i],
               vx[i], vy[i], r[i], cmd[j], steer[j], rpm[j], ws)


def prepare(path):
    path = Path(path)
    meta = json.loads(path.with_suffix('.json').read_text(encoding='utf8'))
    if meta['schema'] != 1 or meta['reference'] != 'rear':
        raise ValueError('이 수집기로 기록한 뒤축 기준 로그가 필요합니다')
    site = meta['site']
    lr = meta['vehicle']['geometry']['lr']
    if not site['marker_verified']:
        print('주의: 마커 보정 미확인. 출력은 점검용입니다.')
    output = path.with_suffix('.cog.csv')
    with path.open(encoding='utf8', newline='') as stream:
        def results():
            for n, group in enumerate(segments(csv.DictReader(stream))):
                for row in convert(group, lr, site['erpm_per_mps'], site['erpm_offset']):
                    yield (n, *row)
        rows = results()
        first = next(rows, None)
        if first is None:
            raise ValueError('사용 가능한 연속 구간 없음. pose, 명령, ERPM, 시간 간격을 확인하세요.')
        with output.open('x', encoding='utf8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow('run_id time x y yaw v_x v_y r cmd_speed cmd_steer motor_rpm ws_mps'.split())
            writer.writerow(first)
            writer.writerows(rows)
    return output
