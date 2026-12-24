"""No ROS master, Jetson or actuators required."""
import csv
import io
import json
import math
import re
from pathlib import Path

import pytest
import yaml

from jetson.__main__ import demo
from jetson.mlcs.data_logger import DataLogger
from jetson.mlcs.mocap_bridge import RearPose
from jetson.session import CAR, HERE, new_log, prepare


@pytest.fixture
def settings(tmp_path):
    site = yaml.safe_load((HERE / 'site.yaml').read_text(encoding='utf8'))
    site['output_dir'] = str(tmp_path)
    return site, yaml.safe_load(CAR.read_text(encoding='utf8'))


def test_circular_motion_and_wrap(settings):
    demo(*settings)


def test_pivot_rotation_and_freeze():
    bridge = RearPose(-.32, -.01, math.pi/2)
    pose = (1, 2, .1, 0, 0, 0, 1)
    rear, raw, valid = bridge.update(0, 0, pose)
    assert valid and raw == (1, 2, 0)
    assert rear[:3] == pytest.approx((1.01, 1.68, math.pi/2))
    for i in range(1, 5):
        _, _, valid = bridge.update(i/100, .01, pose)
    assert not valid
    assert not bridge.update(.05, .01, (0,) * 7)[2]


def test_stale_samples_are_not_reused(settings):
    stream = io.StringIO()
    log = DataLogger(stream, settings[0])
    log.receive('cmd', 100, .8, -.2)
    log.receive('vesc', 100, 2000, 1, 2, .1, 11)
    log.receive('servo', 100, .5)
    for t in (10, 10, 9, 10.3):
        log.pose(t, t+90, (1, 2, .1, 0, 0, 0, 1))
    rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
    assert len(rows) == 2 and log.rejected == 2 and log.complete == 1
    assert float(rows[0]['motor_rpm']) == 2000
    assert all(rows[1][k] == '' for k in ('cmd_speed', 'motor_rpm', 'servo_position'))


def test_no_interpolation_across_gaps_and_missing_commands(settings):
    site, vehicle = settings
    path = new_log(site, vehicle)
    with path.open('w', newline='') as f:
        log = DataLogger(f, site)
        for i in range(400):
            t = i * .01
            if 90 <= i < 130:
                continue
            if not 220 <= i < 280:
                log.receive('cmd', t, 1., 0.)
            log.receive('vesc', t, 3300, None, 2, .1, 12)
            log.pose(t, t, (t, 0., 0., 0., 0., 0., 1.))
    with prepare(path).open() as f:
        rows = list(csv.DictReader(f))
    assert {int(r['run_id']) for r in rows} == {0, 1, 2}
    for row in rows:
        t = float(row['time'])
        assert not (0.9 <= t < 1.3 or 2.41 <= t < 2.8)
        assert float(row['x']) == pytest.approx(t + .15616)
        assert float(row['v_x']) == pytest.approx(1)
        assert row['ws_mps'] == ''
    with pytest.raises(FileExistsError):
        prepare(path)


def test_reject_wrong_reference(settings):
    path = new_log(*settings)
    meta = path.with_suffix('.json')
    info = json.loads(meta.read_text(encoding='utf8'))
    info['reference'] = 'front'
    meta.write_text(json.dumps(info), encoding='utf8')
    with pytest.raises(ValueError, match='뒤축'):
        prepare(path)


def test_no_vehicle_control_or_tf_publishers():
    for path in Path(HERE).rglob('*.py'):
        if path.parent.name in ('jetson', 'mlcs'):
            made = re.findall(r'create_publisher\((.*)\)', path.read_text(encoding='utf8'))
            # 제어판만 예외: 조이스틱 노드의 상한을 낮추는 두 토픽. 주행 명령은 어디에도 없다
            allowed = (["Float64, '/slip/speed_limit', 10", "Float64, '/slip/steer_limit', 10"]
                       if path.name == 'panel.py' else [])
            assert made == allowed, path
