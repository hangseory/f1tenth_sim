"""SysID on a virtual car with known answers, and the panel's refusal rules. No ROS traffic needed."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from jetson import sysid
from jetson.session import CAR, HERE
from jetson.tests import virtual_car
from jetson.tests.virtual_car import TRUTH


@pytest.fixture
def settings(tmp_path):
    site = yaml.safe_load((HERE / 'site.yaml').read_text(encoding='utf8'))
    site.update(output_dir=str(tmp_path / 'out'), erpm_per_mps=4203., erpm_offset=0.)
    return site, yaml.safe_load(CAR.read_text(encoding='utf8'))


def test_virtual_car_is_recovered(settings, tmp_path, monkeypatch):
    site, vehicle = settings
    keep = {0, 1, 4, 5, 8, 9, 10, 11, 14, 16, 18, 20, 21}      # 원 4, 한계 4, 속도 1, 조향 2, 자유, 검증
    train, valid, _ = virtual_car.record_all(site, vehicle, lambda i, tag: i in keep or tag in ('free', 'valid'))
    result, car = sysid.identify(site, train, valid, say=lambda m: None, limit=120)
    cal, steer = result['calibration'], result['steering']
    assert cal['offset_x'] == pytest.approx(TRUTH['offset_x'], abs=.005)
    assert cal['offset_y'] == pytest.approx(TRUTH['offset_y'], abs=.005)
    assert cal['yaw_offset'] == pytest.approx(TRUTH['yaw_offset'], abs=.005)
    assert cal['erpm_per_mps'] == pytest.approx(TRUTH['gain'], rel=.03)
    for cmd in (.2, .4):
        got = np.interp(cmd, steer['map_cmd'], steer['map_act'])
        assert got == pytest.approx(np.interp(cmd, TRUTH['map_cmd'], TRUTH['map_act']), rel=.06)
    assert result['servo']['delay'] == pytest.approx(TRUTH['delay'], abs=.021)
    assert result['wheel']['tau'] == pytest.approx(TRUTH['tau'], abs=.05)
    loss = {k: result['validation'][k]['loss'] for k in ('before', 'after')}
    assert loss['after'] < .3*loss['before']

    # 적용은 car.yaml을 건드리지 않고, 나빠진 결과는 거부한다
    config = tmp_path / 'config' / 'car.yaml'
    config.parent.mkdir()
    config.write_text('original')
    monkeypatch.setattr(sysid, 'CAR', config)
    fit = tmp_path / 'fit'
    fit.mkdir()
    (fit / 'car1.yaml').write_text(yaml.safe_dump(car))
    (fit / 'report.json').write_text(json.dumps(result))
    assert sysid.apply_command(site, fit).name == 'car1.yaml'
    assert config.read_text() == 'original'
    result['validation']['after'] = result['validation']['before']
    (fit / 'report.json').write_text(json.dumps(result))
    with pytest.raises(ValueError):
        sysid.apply_command(site, fit)


def test_panel_refuses_unsafe_actions(monkeypatch):
    panel = pytest.importorskip('jetson.panel')
    ros = SimpleNamespace(caps=None, moving=lambda: False)
    p = panel.Panel.__new__(panel.Panel)
    p.ros, p.step, p.cond, p.lines, p.count = ros, 'measure', 0, [], 0
    p.jobs = {k: SimpleNamespace(on=False, running=lambda k=k: p.jobs[k].on) for k in ('drive', 'record', 'natnet', 'fit')}
    p.do_select(dict(step='measure'))
    assert ros.caps == (None, 1.2)
    p.do_select(dict(step='circle', cond=0))
    assert ros.caps == (.2, 1.2)
    ros.moving = lambda: True
    with pytest.raises(panel.Refuse, match='상한'):
        p.do_select(dict(step='circle', cond=2))
    assert ros.caps == (.2, 1.2)
    p.jobs['drive'].on = True
    with pytest.raises(panel.Refuse, match='바퀴'):
        p.do_drive(dict(on=False))
    p.jobs['record'].on = True
    with pytest.raises(panel.Refuse, match='기록 중'):
        p.do_select(dict(step='free'))
