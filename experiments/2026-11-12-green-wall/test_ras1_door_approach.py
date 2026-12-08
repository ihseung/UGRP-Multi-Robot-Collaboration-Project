import math

import numpy as np
import pytest

from run_ras1_door_approach import blocked, choose_step, choose_wall_step


class VisibleProjection:
    use_raw = False

    def ground_pixels(self, points):
        return np.array([[180., 306.], [485., 308.]])


def door(heading=0., distance=.31, lateral=0.):
    n = np.array([math.cos(heading), math.sin(heading)])
    t = np.array([-n[1], n[0]])
    center = distance*n + lateral*t
    return dict(toward=n.tolist(), center=center.tolist(), wall_plane_m=distance,
                jambs=[(center + side*t).tolist() for side in (-.095,.095)])


def test_turns_body_toward_door_normal():
    assert choose_step(door(heading=-.45), VisibleProjection(), .22)[0] == 'rotate-right'


def test_corrects_lateral_alignment_before_forward():
    assert choose_step(door(lateral=.07), VisibleProjection(), .22)[0] == 'forward'
    action, _, _, bound = choose_step(door(), VisibleProjection(), .22)
    assert action == 'right'
    assert .31 - bound[0] >= .22


def test_stops_at_the_target_and_refuses_threshold_overrun():
    assert choose_step(door(distance=.222), VisibleProjection(), .22) is None
    with pytest.raises(ValueError, match='outside'):
        choose_step(door(distance=.095), VisibleProjection(), .13)


def test_obstacles_on_the_near_side_veto_the_step():
    opening = door()
    assert blocked(opening, [[.1,.03]], 'right', np.array([.06,0.]))
    assert not blocked(opening, [[.34,.03]], 'right', np.array([.06,0.]))


def test_corrects_four_degrees_even_at_the_requested_distance():
    move = choose_step(door(heading=math.radians(-4.1), distance=.197),
                       VisibleProjection(), .195)
    assert move[0] == 'rotate-right'


@pytest.mark.parametrize('scenario', ['no_wall', 'visible_door', 'follow_wall'])
def test_one_run_searches_aligns_and_stops(monkeypatch, tmp_path, scenario):
    import json
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace

    import run_ras1_door_approach as runner

    pose = {3:740, 4:2320, 5:1320, 6:1500}
    moves, stops, camera_commands = [], [], []
    class Camera:
        def set(self, *_):
            pass

        def read(self):
            return True, np.full((480, 640, 3), 120, dtype=np.uint8)

        def release(self):
            pass

    class Servo:
        def write_servo(self, joint, value, _duration):
            pose[joint] = value
            camera_commands.append((joint, value))

    states = [
        door(heading=-.47, distance=.45, lateral=-.08),
        door(heading=math.radians(-4.1), distance=.31, lateral=.05),
        door(heading=math.radians(-.8), distance=.31, lateral=.05),
        door(heading=math.radians(-.8), distance=.31, lateral=.014),
        door(heading=math.radians(-.8), distance=.224, lateral=.014),
    ]

    def simulate_geometry(_images, _projection):
        completed = len(moves) - (2 if scenario == 'follow_wall' else 0)
        if scenario == 'no_wall' or completed < 0 or (completed == 0 and pose[6] != 1170):
            raise ValueError('no visible door')
        if completed == 4 and pose[3] == 740:
            raise ValueError('door feet left the frame')
        return dict(states[completed], width_m=.19)

    def simulate_wall(_images, _projection):
        if scenario == 'follow_wall' and len(moves) < 2 and pose[6] == 1500:
            return dict(toward=[1.,0.], wall_plane_m=.31, span_m=[-.20,.30])
        raise ValueError('no visible wall')

    driver = SimpleNamespace(
        ControlError=RuntimeError,
        MotorTransport=object,
        ServoTransport=Servo,
        load_pose_state=lambda: dict(pose),
        acquire_actuator_lease=lambda **_: nullcontext(),
        stop_all=lambda _, context: stops.append(context),
        probe_hardware=lambda: {'battery_mv': 7550},
        drive_speeds=lambda action, _: action,
        _run_motion=lambda _, action, __: moves.append((action,pose[6])),
    )
    monkeypatch.setitem(sys.modules, 'masterpi_control', driver)
    monkeypatch.setattr(runner.socket, 'gethostname', lambda: 'ras1')
    monkeypatch.setattr(runner.cv2, 'VideoCapture', lambda *_: Camera())
    monkeypatch.setattr(runner, 'CameraProjection', lambda *_: VisibleProjection())
    monkeypatch.setattr(runner, 'geometry', simulate_geometry)
    monkeypatch.setattr(runner, 'wall_geometry', simulate_wall)
    monkeypatch.setattr(runner, 'obstacle_points', lambda *_: [])
    monkeypatch.setattr(runner.time, 'sleep', lambda _: None)
    monkeypatch.setattr(runner.signal, 'signal', lambda *_: None)
    monkeypatch.setattr(runner.signal, 'alarm', lambda *_: None)
    lens = tmp_path/'lens.json'
    lens.write_text('{}')
    args = SimpleNamespace(output=tmp_path/'run', runtime=tmp_path,
                           lens=lens, stop_distance_cm=22., move=True)

    assert runner.run(args) == (scenario == 'no_wall')
    result = json.loads((args.output/'result.json').read_text())
    assert result['stopped']
    assert stops[-1] == 'door-approach-final'
    assert pose[6] == 1500
    if scenario == 'no_wall':
        assert not moves
        assert result['status'] == 'hold'
        assert not result['observations']
        return
    actions = ['rotate-right', 'rotate-right', 'forward', 'right']
    if scenario == 'follow_wall':
        actions = ['backward', 'backward', *actions]
        assert [item['phase'] for item in result['commands'][:2]] == ['follow_green_wall'] * 2
    assert moves == [(action,1500) for action in actions]
    assert (3,650) in camera_commands
    assert abs(result['observations'][-1]['heading_deg']) < 2.
    assert result['observations'][-1]['label'].startswith('finish-')
    assert result['status'] == 'in_front_of_door'



def test_wall_search_keeps_a_side_and_rejects_an_obstacle_or_unsupported_end():
    wall = dict(toward=[1.,0.], wall_plane_m=.31, span_m=[-.25,.30])
    command = choose_wall_step([wall], [], direction=-1, previous=wall)
    assert command[0] == 'backward'
    assert command[3] == -1
    with pytest.raises(ValueError, match='no supported clear step'):
        choose_wall_step([wall], [[.04,-.07]], direction=-1, previous=wall)
    with pytest.raises(ValueError, match='no supported clear step'):
        choose_wall_step([dict(wall, span_m=[-.085,.30])], [], direction=-1, previous=wall)
    corner = dict(toward=[0.,-1.], wall_plane_m=.14, span_m=[-.24,.42])
    with pytest.raises(ValueError, match='no supported clear step'):
        choose_wall_step([wall, corner], [], direction=-1, previous=wall)


def test_ras2_uses_its_own_translation_mapping():
    from run_ras1_door_approach import RAS2_AXES

    wall = dict(toward=[1., 0.], wall_plane_m=.31, span_m=[-.25,.30])
    assert choose_wall_step([wall], [], direction=-1, axes=RAS2_AXES)[:2] == ('backward', 35)
    assert choose_step(door(distance=.31), VisibleProjection(), .22, RAS2_AXES)[:2] == ('right', 35)


def test_ugrp1_uses_forward_for_chassis_forward_motion():
    from ras2_wall_perimeter import Perimeter
    from run_ras1_door_approach import UGRP1_AXES

    side_wall = dict(toward=[0., -1.], wall_plane_m=.25, span_m=[0., .28])
    tracker = Perimeter(forward_action='forward')
    assert tracker.plan([side_wall], [], True)[0] == 'forward'
    assert choose_step(door(distance=.31), VisibleProjection(), .22, UGRP1_AXES)[:2] == ('forward', 35)


def test_ugrp1_obstacle_perception_accepts_pinhole_distortion():
    from ras1_door_observation import CameraProjection
    from run_ras1_door_approach import obstacle_points

    pose = {3: 536, 4: 2320, 5: 1320, 6: 1256}
    profile = dict(model='opencv_pinhole', K=[[650., 0., 320.], [0., 650., 240.], [0., 0., 1.]],
                   D=[0.] * 5)
    assert obstacle_points(wall_frame((32, 32, 32)), pose, CameraProjection(profile, pose)) == []


def test_perimeter_aligns_the_body_and_turns_at_a_joined_corner():
    from ras2_wall_perimeter import Perimeter

    tracker = Perimeter()
    straight = dict(toward=[0., -1.], wall_plane_m=.25, span_m=[0., .28])
    ahead = dict(toward=[1., 0.], wall_plane_m=.22, span_m=[-.27, .1])
    assert tracker.plan([dict(ahead, wall_plane_m=.31)], [], True)[2] == 'perimeter_align'
    tracker.yaw = 90.
    forward = tracker.plan([straight], [], True)
    assert (forward[0], forward[2]) == ('right', 'perimeter_forward')
    with pytest.raises(ValueError, match='does not join'):
        tracker.plan([straight, dict(ahead, span_m=[.05, .25])], [], True)
    assert tracker.plan([straight, ahead], [], True)[2] == 'perimeter_corner'
    tracker.yaw = 180.
    assert tracker.plan([straight], [], True)[2] == 'perimeter_forward'
    assert tracker.corners == 1


def test_perimeter_requires_measured_return_and_full_turn():
    from ras2_wall_perimeter import Perimeter

    tracker = Perimeter()
    tracker.anchor = (tracker.xy.copy(), 0., 0.)
    tracker.corners = 4
    tracker.travel = 2.
    tracker.yaw = 250.
    assert not tracker.closed()
    tracker.yaw = 362.
    tracker.xy[0] = .45
    assert not tracker.closed()
    tracker.xy[0] = .08
    assert tracker.closed()


def test_perimeter_drives_a_rectangular_lap_using_wall_observations():
    import numpy as np
    from ras2_wall_perimeter import Perimeter, rotation

    tracker = Perimeter()
    tracker.xy[:] = (.42, .25)
    room = np.array([[0., 0.], [1.6, 0.], [1.6, 1.35], [0., 1.35]])
    normals = np.array([[0., -1.], [1., 0.], [0., 1.], [-1., 0.]])
    for _ in range(360):
        rot = rotation(tracker.yaw)
        walls = []
        for i, normal in enumerate(normals):
            points = (room[[i, (i + 1) % 4]] - tracker.xy) @ rot
            nx, ny = rot.T @ normal
            if nx < .5 and ny > -.5:
                continue
            distance = float(points[0] @ [nx, ny])
            assert distance >= .16
            if distance > .75:
                continue
            span = sorted(points @ [-ny, nx])
            walls.append(dict(toward=[nx, ny], wall_plane_m=distance, span_m=span))
        command = tracker.plan(walls, [], True)
        if command is None:
            break
        action, duration, phase = command
        if phase == 'perimeter_forward':
            assert action == 'right'
            tracker.update(np.array([.24 * duration, 0.]), 0.)
        else:
            tracker.update(np.zeros(2), (1 if action == 'rotate-left' else -1) * 80. * duration)
    assert tracker.closed()
    assert tracker.corners == 4


class TestFloorProjection:
    def rectify(self, image):
        return image

    def floor_contacts(self, pixels):
        u, v = np.asarray(pixels).T
        return np.column_stack((.35 - (v - 300.) * .002, (320. - u) * .0015)), np.ones(len(u), dtype=bool)


def wall_frame(floor, *, opening=True, different_planes=False):
    import cv2

    image = np.full((480, 640, 3), floor, dtype=np.uint8)
    wall = (68, 145, 30)
    image[40:301, 40:234] = wall
    image[40:371 if different_planes else 301, 401:600] = wall
    if not opening:
        image[40:301, 234:401] = wall
    return cv2.imencode('.jpg', image)[1].tobytes()


@pytest.mark.parametrize('floor', [(32, 32, 32), (25, 40, 218), (220, 50, 40), (170, 170, 170)])
def test_green_walls_and_opening_ignore_floor_colour(floor):
    from ras1_door_observation import geometry, wall_lines

    frames = [wall_frame(floor)] * 5
    projection = TestFloorProjection()
    assert wall_lines(frames, projection, limit=2)[0]['wall_plane_m'] == pytest.approx(.35, abs=.01)
    opening = geometry(frames, projection)
    assert opening['wall_plane_m'] == pytest.approx(.35, abs=.01)
    assert opening['width_m'] == pytest.approx(.25, abs=.02)


@pytest.mark.parametrize('scene', [dict(opening=False), dict(different_planes=True)])
def test_door_requires_a_gap_between_coplanar_green_walls(scene):
    from ras1_door_observation import geometry

    with pytest.raises(ValueError, match='agreeing door views'):
        geometry([wall_frame((25, 40, 218), **scene)] * 5, TestFloorProjection())
