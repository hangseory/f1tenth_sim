"""MPC 로그에서 행동 모방용 입력과 사후 분석용 미래 정답을 따로 꺼낸다."""
import numpy as np


def _segments(data):
    """같은 번호인 연속 행만 하나의 시계열로 쓸 수 있다."""
    valid = np.asarray(data['valid'], dtype=bool)
    ep, step, done = data['ep'], data['step'], data['done']
    cut = ((ep[1:] != ep[:-1]) | (step[1:] != step[:-1] + 1)
           | done[:-1] | ~valid[:-1] | ~valid[1:])
    return valid, np.cumsum(np.r_[0, cut])[:valid.size]


def history_indices(data, length, previous_action=False):
    """현재 행을 포함한 연속 관측 인덱스 [B, length]. 이전 명령 사용 시 한 행 더 확인한다."""
    if not isinstance(length, (int, np.integer)) or length < 1:
        raise ValueError('length는 1 이상의 정수여야 합니다.')
    valid, segment = _segments(data)
    starts = np.arange(int(previous_action), len(valid) - length + 1)
    ends = starts + length - 1
    keep = valid[ends] & (segment[starts - int(previous_action)] == segment[ends])
    return starts[keep, None] + np.arange(length)


def action_batch(data, indices, previous_action=False):
    """행동 모방용 이력과 마지막 시점의 MPC 명령만 반환한다. indices는 history_indices의 부분집합."""
    idx = np.asarray(indices)
    if idx.ndim != 2 or not idx.shape[1] or idx.dtype.kind not in 'iu':
        raise ValueError('indices는 [배치, 이력 길이] 형태의 정수 배열이어야 합니다.')
    valid, segment = _segments(data)
    first, row = idx[:, 0], idx[:, -1]
    if (np.any(idx < int(previous_action)) or np.any(idx >= len(valid))
            or np.any(idx[:, 1:] != idx[:, :-1] + 1) or not valid[row].all()
            or np.any(segment[first - int(previous_action)] != segment[row])):
        raise ValueError('유효한 한 에피소드 안에서 연속된 행을 선택하세요.')
    motion = np.stack([data['ws'][idx], data['r'][idx]], axis=-1)
    if previous_action:
        motion = np.concatenate([motion, data['u_exec'][idx - 1]], axis=-1)
    return dict(lidar=data['lidar'][idx], motion=motion, u=data['u'][row], row=row)


def _ego_xy(pose, targets):
    """현재 차체 좌표계로 변환한다. 앞이 +x, 왼쪽이 +y다."""
    delta = targets[..., :2] - pose[:, None, :2]
    c, s = np.cos(pose[:, 2:3]), np.sin(pose[:, 2:3])
    dx, dy = delta[..., 0], delta[..., 1]
    return np.stack([dx*c + dy*s, dy*c - dx*s], axis=-1)


def future_targets(data, horizons):
    """horizons 스텝 후 원래 MPC 계획과 실현값. mask가 참인 행·시점에서 둘을 비교한다."""
    k = np.asarray(horizons)
    plans = data['mpc_pose']
    if (k.ndim != 1 or not k.size or k.dtype.kind not in 'iu'
            or np.any(k < 1) or np.any(k >= plans.shape[1])):
        raise ValueError(f'horizons는 1부터 {plans.shape[1] - 1}까지의 정수 목록이어야 합니다.')
    k = k.astype(np.intp)
    valid, segment = _segments(data)
    pose = data['pose']
    plan_xy = _ego_xy(pose, plans[:, k])
    plan_vx = data['mpc_x'][:, k, 3]
    plan_mask = valid[:, None] & np.isfinite(plan_xy).all(axis=2) & np.isfinite(plan_vx)

    # t+k는 t+k-1행의 전이 결과다. 완주로 종료된 마지막 전이도 사용할 수 있다.
    end = np.arange(len(valid))[:, None] + k - 1
    j = np.minimum(end, len(valid) - 1)
    actual_xy = _ego_xy(pose, data['pose_next'][j])
    actual_vx = data['x_next'][j, 3]
    mask = (plan_mask & (end < len(valid)) & (segment[:, None] == segment[j])
            & np.isfinite(actual_xy).all(axis=2) & np.isfinite(actual_vx))
    return dict(plan_xy=np.where(plan_mask[..., None], plan_xy, np.nan),
                plan_vx=np.where(plan_mask, plan_vx, np.nan),
                actual_xy=np.where(mask[..., None], actual_xy, np.nan),
                actual_vx=np.where(mask, actual_vx, np.nan),
                plan_mask=plan_mask, mask=mask)
