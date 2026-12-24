"""SysID procedure shown by the panel. Limits only cap the joystick, nothing here commands motion.

conditions: (steer rad or None, speed m/s). `need` is seconds per condition and direction (coverage display).
"""
# 1호차 센서리스 모터는 약 0.75~1.03 m/s에서 로터를 놓친 기록이 있어 정속 시험은 1.2 m/s부터 한다
HARD_SPEED = 2.4           # 조이스틱 노드에 거는 절대 상한. 단계별 상한은 이보다 낮을 때만 듣는다
CIRCLES = [(a, v) for a in (0.20, 0.30, 0.40, 0.47) for v in (1.2, 1.5, 1.8)]

STEPS = [
    dict(id='measure', title='무게와 치수', power='none', record=False,
         how=['주행 상태 그대로(배터리, 마커 포함) 저울에 올려 전체 무게를 잰다.',
              '앞바퀴만, 뒷바퀴만 저울에 올려 각각 잰다. 반대쪽 축은 저울 높이만큼 괸다.',
              '줄자로 앞뒤 축 중심 거리를 잰다. 값은 아래 칸에 저장한다.'],
         check='앞 + 뒤 합이 전체와 2% 이내'),
    dict(id='push', title='손으로 밀어 마커 보정', power='none', record=True, drive=False,
         how=['구동 프로그램은 끈 채로, 앞으로 똑바로 2 m 이상 천천히 민다.',
              '핸들을 꺾은 상태로 왼쪽 원 한 바퀴, 오른쪽 원 한 바퀴를 천천히 민다 (0.3 m/s 정도).',
              '바퀴가 옆으로 끌리지 않게 민다. 뒤로 당긴 구간은 자동으로 빠진다.'],
         check='좌우 회전 각 3초 이상'),
    dict(id='check', title='전원과 통신 확인', power='battery', record=False, drive=True, discrete=False,
         conditions=[(None, 1.2)],
         how=['바퀴를 띄운 상태에서 구동을 시작한다.',
              'VESC 오류 없음, 전압 정상, 조이스틱 연결을 위쪽 상태 칸에서 확인한다.',
              '트리거를 살짝 당겨 바퀴가 앞으로 도는지, 스틱 왼쪽에 바퀴가 왼쪽으로 꺾이는지 본다.'],
         check='오류 0, 모캡·VESC·명령 모두 수신'),
    dict(id='circle', title='정속 원선회 (조향 맵)', power='battery', record=True, drive=True, discrete=True,
         conditions=CIRCLES, need=5,
         how=['아래에서 조향각과 속도를 고른다. 스틱과 트리거를 끝까지 밀면 그 값으로 고정된다.',
              '왼쪽으로 5초 이상, 멈췄다가 오른쪽으로 5초 이상 돈다.',
              '기록을 켜 둔 채 조건을 바꿔 가며 이어서 돌아도 된다.'],
         check='조건마다 좌우 5초'),
    dict(id='speed', title='속도 계단 (구동계)', power='battery', record=True, drive=True, discrete=True,
         conditions=[(0.30, 1.8), (0.30, 1.5)],
         how=['스틱을 끝까지 민 채로 트리거를 한 번에 끝까지 당겨 1.5초 유지하고 한 번에 놓는다.',
              '완전히 멈춘 뒤 반복한다. 방향마다 5회 이상.'],
         check='가속·정지 10회 이상'),
    dict(id='steer', title='조향 계단 (서보)', power='battery', record=True, drive=True, discrete=True,
         conditions=[(0.30, 1.4), (0.40, 1.4), (0.30, 1.8)],
         how=['트리거를 끝까지 당긴 채 스틱을 왼쪽 끝, 오른쪽 끝으로 번갈아 튕긴다.',
              '각 방향 0.8초 정도 유지한다. 조건마다 8회 이상.'],
         check='좌우 전환 20회 이상'),
    dict(id='limit', title='한계 원선회 (타이어)', power='battery', record=True, drive=True, discrete=True,
         conditions=[(0.30, 2.0), (0.20, 2.4), (0.30, 2.3)], need=4,
         how=['미끄러져 바깥으로 벌어지는 것이 정상이다. 벽까지 2 m 이상 남기고 시작한다.',
              '낮은 속도부터 시도한다. 조건마다 좌우 4초 이상. 위험하면 트리거를 놓는다.'],
         check='횡가속 상위 5%가 3 m/s² 이상'),
    dict(id='free', title='자유 주행 (학습용)', power='battery', record=True, drive=True, discrete=False,
         conditions=[(None, 2.0), (None, 2.4)],
         how=['8자, 슬라럼, 가감속을 섞어 1분 이상 자유롭게 달린다. 2~3회 나눠 기록한다.'],
         check='합계 2분 이상'),
    dict(id='valid', title='자유 주행 (검증용)', power='battery', record=True, drive=True, discrete=False,
         conditions=[(None, 2.0), (None, 2.4)],
         how=['학습용과 다른 경로로 1분 이상 달린다. 이 기록은 맞춤에 쓰지 않고 채점에만 쓴다.'],
         check='1분 이상'),
    dict(id='fit', title='동정과 시뮬 적용', power='none', record=False,
         how=['동정 실행을 누른다. 젯슨에서 2~5분 걸린다. 구동은 꺼 둔다.',
              '결과의 검증 오차가 줄었는지, 주의 항목이 받아들일 만한지 확인한다.',
              '적용하면 시뮬레이터에서 car1 이름으로 쓸 수 있다.'],
         check='1호차 동정 손실 < 다른 차 계수 손실'),
]
BY_ID = {s['id']: s for s in STEPS}
TAGS = [s['id'] for s in STEPS if s.get('record')]
