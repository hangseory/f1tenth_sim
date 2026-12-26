"""MPC 최적화만 대체하고 실제 트랙·센서·동역학으로 로그를 검사한다."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from yax_twin import Track, load_car  # noqa: E402
from yax_twin.teacher import collect, make_parser  # noqa: E402
from yax_twin.viewer import save_replay  # noqa: E402


class ScriptedMPC:
    def __init__(self, car, track, *, N, **kwargs):
        self.N = N

    def reset(self):
        self.step = 0

    def solve(self, x):
        # 계획의 시간축과 재계획한 다음 스텝이 혼동되면 서로 다른 값이 나온다.
        k = np.arange(self.N + 1)
        states = np.repeat(x[:, None], self.N + 1, axis=1)
        states[0] += 0.05 * k
        states[1] += 0.01 * k
        actions = np.array([1.0 + 0.1 * self.step + 0.01 * k[:-1], 0.15 - 0.01 * k[:-1]])
        self.step += 1
        return actions[:, 0], dict(X=states, U=actions, ok=True, stats='Solve_Succeeded')


def settings(*extra):
    return make_parser().parse_args(['--N', '4', '--fixed-start', '--max-steps', '3', *extra])


def test_teacher_alignment_and_archive(tmp_path):
    frames = []
    args = settings('--episodes', '2')
    data = collect(args, lambda env, row: frames.append(row), mpc_factory=ScriptedMPC)
    path = tmp_path / 'teacher.npz'
    np.savez_compressed(path, **data)
    with np.load(path, allow_pickle=False) as archive:
        d = dict(archive)
    assert len(frames) == 6
    np.testing.assert_array_equal(d['ep'], [0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(d['step'], [0, 1, 2, 0, 1, 2])
    np.testing.assert_allclose(d['t'], d['step'] * d['dt'])
    np.testing.assert_array_equal(d['done'], [False, False, True] * 2)
    np.testing.assert_array_equal(d['end_reason'][d['done']], ['max_steps'] * 2)
    assert d['ok'].all() and d['valid'].all() and not d['collision'].any()
    assert np.all(d['solve_ms'] >= 0)
    assert d['lidar'].shape == (6, 1081) and d['lidar_angles'].shape == (1081,)
    assert d['state'].shape == (6, 19)
    assert d['mpc_x'].shape == (6, 5, 9)
    assert d['mpc_u'].shape == (6, 4, 2)
    assert d['mpc_pose'].shape == (6, 5, 3)
    assert d['N'] == 4 and d['track'] == 'o_track'
    assert len(str(d['run_id'])) == 32
    assert d['x_names'][3] == 'vx' and d['u_names'].tolist() == ['ws_ref', 'delta_ref']
    assert json.loads(str(d['car_json'])) == load_car().raw

    np.testing.assert_allclose(d['x'][:, [7, 5, 8]], np.column_stack([d['ws'], d['r'], d['delta']]))
    np.testing.assert_allclose(d['mpc_x'][:, 0], d['x'])
    np.testing.assert_allclose(d['mpc_pose'][:, 0], d['pose'], atol=1e-6)
    np.testing.assert_allclose(d['mpc_u'][:, 0], d['u'])
    np.testing.assert_allclose(d['mpc_u'][:, 1, 0], 1.01 + 0.1 * d['step'])
    xy = Track.load('o_track').xy(0.2, 0.04)
    np.testing.assert_allclose(d['mpc_pose'][0, 4, :2], xy, atol=1e-6)
    np.testing.assert_allclose(d['u_cmd'][:, 1], load_car().steer_actual_to_cmd(0.15))
    np.testing.assert_allclose(d['u_exec'], d['u'])
    np.testing.assert_array_equal(d['has_prev'], d['step'] > 0)
    np.testing.assert_array_equal(d['prev_u_exec'][~d['has_prev']], 0.)
    for key in ('pose', 'x'):
        np.testing.assert_allclose(d[key + '_next'][~d['done']], d[key][d['has_prev']])
        np.testing.assert_allclose([f[key] for f in frames], d[key])


def test_terminal_label_depends_on_end_reason(monkeypatch):
    monkeypatch.delenv('YAX_CAR', raising=False)
    lap = collect(settings('--laps', '0.0001'), mpc_factory=ScriptedMPC)
    assert lap['done'].tolist() == [True] and lap['end_reason'][0] == 'lap'
    assert lap['valid'][0]

    # 트랙과 무관하게 고정 조향을 유지하면 O자 트랙에서 벽에 닿는다.
    d = collect(settings('--max-steps', '50'), mpc_factory=ScriptedMPC)
    assert d['end_reason'][-1] == 'collision' and d['collision'][-1]
    assert d['done'][-1] and not d['valid'][-1] and d['ok'][-1]
    assert d['valid'][:-1].all()


def test_seeded_noise_changes_execution_only():
    args = settings('--domain-rand', '--exec-noise', '0.2', '--seed', '173')
    a, b = (collect(args, mpc_factory=ScriptedMPC) for _ in range(2))
    for key in ('randomization_json', 'lidar', 'x', 'u_exec'):
        np.testing.assert_array_equal(a[key], b[key])
    assert 'mass' in json.loads(a['randomization_json'][0])
    np.testing.assert_allclose(a['u'], a['mpc_u'][:, 0])
    assert not np.allclose(a['u_exec'], a['u'])
    np.testing.assert_allclose(a['prev_u_exec'][1:], a['u_exec'][:-1])


def test_replay_is_self_contained(tmp_path):
    data = collect(settings('--episodes', '2'), mpc_factory=ScriptedMPC)
    data['track'] = np.asarray('custom<track>')
    data['solver_status'] = np.full(6, '</script><script>unsafe()')
    source, output = tmp_path / 'test.npz', tmp_path / 'test.html'
    np.savez_compressed(source, **data)
    with np.load(source, allow_pickle=False) as archive:
        save_replay(archive, source, output)
    html = output.read_text(encoding='utf8')
    assert html.count('</script>') == 1
    scene, _ = json.JSONDecoder().raw_decode(html.split('const scene = ', 1)[1])
    frames, _ = json.JSONDecoder().raw_decode(html.split('const frames = ', 1)[1])
    assert not scene['live'] and scene['track'] == 'custom<track>'
    assert len(frames) == 6 and frames[3]['ep'] == 1 and frames[3]['step'] == 0
    assert len(scene['angles']) == len(frames[0]['beams']) == 271
    np.testing.assert_allclose(frames[1]['plan'], data['mpc_pose'][1, :, :2], atol=1e-5)
    with pytest.raises(ValueError):
        save_replay(data, source, source)
    with pytest.raises(ValueError, match='v2'):
        save_replay({}, source, output)


def test_no_solver_solution(tmp_path):
    class FailingMPC(ScriptedMPC):
        def solve(self, x):
            raise RuntimeError('no solution')

    data = collect(settings(), mpc_factory=FailingMPC)
    assert data['done'].tolist() == [True] and not data['valid'][0]
    assert data['solver_status'][0] == 'no solution'
    np.testing.assert_array_equal(data['u_exec'], [[0., 0.]])
    output = tmp_path / 'failure.html'
    save_replay(data, 'failure.npz', output)
    assert '"u":[null,null]' in output.read_text(encoding='utf8')


@pytest.mark.parametrize('reason', ['solver_failure', 'nonfinite'])
def test_invalid_plan_stops_episode_and_is_excluded(reason):
    class BadMPC(ScriptedMPC):
        def solve(self, x):
            u, info = super().solve(x)
            if self.step == 2:
                if reason == 'nonfinite':
                    info['X'][3, -1] = np.nan  # 첫 제어 명령 자체는 정상
                else:
                    info.update(ok=False, stats='Infeasible_Problem_Detected')
            return u, info

    d = collect(settings('--episodes', '2'), mpc_factory=BadMPC)
    np.testing.assert_array_equal(d['valid'], [True, False] * 2)
    np.testing.assert_array_equal(d['done'], [False, True] * 2)
    np.testing.assert_array_equal(d['end_reason'][d['done']], [reason] * 2)
    np.testing.assert_array_equal(d['u_exec'][d['done']], 0.)
    assert np.isfinite(d['x_next']).all()
