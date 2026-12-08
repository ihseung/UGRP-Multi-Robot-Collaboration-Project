"""Exercise directional search and threshold alignment with synthetic observations."""
import math

import cv2
import numpy as np
import pytest

from directed_door import (
    DIRECTIONS, STAGING, DoorMap, Doorway, doorway_clearance, recenter_step, run_directed,
    step_clear, turn_clear, turn_step,
)
from ras1_door_observation import door_candidates
from ras2_wall_perimeter import angle, rotation, wrap
from run_ras1_door_approach import AXES, RAS2_AXES, UGRP1_AXES, resume_door_search
from test_ras1_door_approach import TestFloorProjection


class Arena:
    def __init__(self, direction, *, obstructed=False, axes=UGRP1_AXES, door_width=.32):
        bearing = DIRECTIONS[direction]
        self.xy = np.zeros(2)
        self.yaw = 0.
        self.normal = rotation(bearing + 14.)[:, 0]
        center = rotation(bearing) @ [.62, .11]
        tangent = np.array([-self.normal[1], self.normal[0]])
        self.jambs = center + door_width * np.array([-.5, .5])[:, None] * tangent
        self.segments = [np.array([self.jambs[0] - .55 * tangent, self.jambs[0]]),
                         np.array([self.jambs[1], self.jambs[1] + .55 * tangent])]
        self.segments.append(np.array([[.9, -.6], [.9, .6]]) if direction != 'front'
                             else np.array([[-.75, .6], [.9, .6]]))
        self.obstruction = [center - .12 * self.normal] if obstructed else []
        self.commands = []
        self.axes = axes

    def look(self, pan):
        rot = rotation(self.yaw)
        view_yaw = (pan - 1500) * .09
        def seen(point, fov=35.):
            return abs(wrap(angle(point) - view_yaw)) <= fov
        walls = []
        for segment in self.segments:
            local = (segment - self.xy) @ rot
            edge = local[1] - local[0]
            n = np.array([edge[1], -edge[0]]) / np.linalg.norm(edge)
            plane = local[0] @ n
            if plane < 0.:
                n, plane = -n, -plane
            if seen(local.mean(axis=0), 63.) and plane > .02:
                walls.append(dict(toward=n, wall_plane_m=plane,
                                  span_m=sorted(local @ [-n[1], n[0]])))
        jambs = (self.jambs - self.xy) @ rot
        doors = []
        if all(seen(p, 39.) for p in jambs):
            doors.append(dict(jambs=jambs, toward=rot.T @ self.normal))
        obstacles = [(point - self.xy) @ rot for point in self.obstruction]
        return dict(pan=pan, tracking_support=2500, walls=walls, doors=doors, obstacles=obstacles)

    def drive(self, action, duration, view, phase):
        self.commands.append((action, duration, phase))
        if action.startswith('rotate'):
            yaw = duration * (80. if action == 'rotate-left' else -80.)
            delta = np.zeros(2)
        else:
            yaw = 0.
            x, y, _, speed_bound = self.axes[action]
            delta = np.array([x, y]) * (.55 * speed_bound * duration)
        self.xy += rotation(self.yaw) @ delta
        self.yaw = wrap(self.yaw + yaw)
        return delta, yaw, self.look(view['pan'])


@pytest.mark.parametrize('direction', DIRECTIONS)
def test_directed_opening_from_off_axis_start(direction):
    arena, result = Arena(direction), {}
    run_directed(direction, arena.look, arena.drive, UGRP1_AXES, result, move=True)
    assert result['status'] == 'on_doorway_line'
    true_error = arena.jambs.mean(axis=0) - arena.xy
    assert 0. <= true_error @ arena.normal <= .021
    assert np.linalg.norm(true_error) < .031
    assert abs(wrap(angle(arena.normal) - arena.yaw)) <= 4.
    assert any(action == 'forward' for action, _, _ in arena.commands)
    if direction == 'back':
        assert any(phase == 'directed_scan_turn' for _, _, phase in arena.commands)


def test_obstruction_prevents_reaching_threshold():
    arena, result = Arena('front', obstructed=True), {}
    with pytest.raises(ValueError, match='no clear step'):
        run_directed('front', arena.look, arena.drive, UGRP1_AXES, result, move=True)
    assert (arena.jambs.mean(axis=0) - arena.xy) @ arena.normal > .2


def test_short_turn_uses_rectangle_and_can_move_away_if_needed():
    xs = np.linspace(-.4, .4, 101)
    points = np.column_stack((xs, np.full_like(xs, -.149)))
    assert not step_clear(points, None)
    assert turn_clear(points, 'rotate-right', .075)
    points[:, 1] = -.121
    assert not turn_clear(points, 'rotate-right', .075)
    assert recenter_step(points, UGRP1_AXES)[0] == 'left'
    assert recenter_step(np.vstack((points, -points)), UGRP1_AXES) is None


def test_resume_accounts_for_a_well_measured_pulse_below_the_progress_threshold():
    command = dict(action='rotate-right', phase='directed_scan_turn', confirmed_motion=False,
                   measured_yaw_deg=-.40, measured_xy_m=[.001, -.001],
                   tracking=dict(inliers=150, residual_median_height=.002))
    pose = dict(x_m=0., y_m=0., yaw_deg=-83.2)
    prior = dict(robot='ras1', direction='right', stopped=True, route=[pose], commands=[command])
    assert resume_door_search(prior, 'ras1', 'right')['yaw_deg'] == pytest.approx(-83.6)
    assert turn_step(-6.8, minimum=.075) == ('rotate-right', .075)
    command['tracking']['inliers'] = 12
    with pytest.raises(ValueError, match='unknown chassis motion'):
        resume_door_search(prior, 'ras1', 'right')


def test_stationary_mode_does_not_send_drive_commands():
    arena, result = Arena('front'), {}
    run_directed('front', arena.look, arena.drive, UGRP1_AXES, result, move=False)
    assert 'selected_door' in result
    assert arena.commands == []


def test_search_only_can_turn_to_an_unseen_door_without_approaching():
    arena, result = Arena('back'), {}
    run_directed('back', arena.look, arena.drive, UGRP1_AXES, result, move=True, search_only=True)
    assert result['status'] == 'door_found'
    assert arena.commands
    assert all(action.startswith('rotate') for action, _, _ in arena.commands)
    assert np.allclose(arena.xy, 0.)


def test_right_search_includes_rear_quadrant_and_narrow_gaps():
    state = DoorMap()
    bearing = rotation(-155.)
    jambs = (np.array([[.65, -.06], [.65, .06]]) @ bearing.T)
    state.add_door(Doorway(jambs.copy(), bearing[:, 0]))
    state.add_door(Doorway(jambs.copy(), bearing[:, 0]))
    assert state.pick('right', search_only=True) is not None
    assert state.pick('left', search_only=True) is None
    assert doorway_clearance(state.pick('right'))[0] < 0.
    arena, result = Arena('right'), {}
    run_directed('right', arena.look, arena.drive, UGRP1_AXES, result, move=True, search_only=True)
    assert result['status'] == 'door_found'
    assert abs(result['surveyed_headings_deg'][-1]) >= 174.
    assert all(action.startswith('rotate') for action, _, _ in arena.commands)


def test_confirmed_door_is_retained_if_later_search_turn_cannot_continue():
    arena, result = Arena('right'), {}
    arena.yaw = -80.
    start = dict(x_m=0., y_m=0., yaw_deg=arena.yaw)
    def interrupted(*_):
        raise ValueError('unverified rotation')
    with pytest.raises(ValueError, match='unverified rotation'):
        run_directed('right', arena.look, interrupted, UGRP1_AXES, result, move=True,
                     search_only=True, start=start)
    assert result['selected_door']['observations'] >= 2


@pytest.mark.parametrize('width,expected', [(.32, 'on_doorway_line'), (.163, 'aligned_before_narrow_door')])
def test_resume_reacquires_saved_door_before_driving_to_its_safe_target(width, expected):
    arena, result = Arena('right', door_width=width), {}
    arena.yaw = -80.
    start = dict(x_m=0., y_m=0., yaw_deg=arena.yaw)
    saved = Doorway(arena.jambs, arena.normal, observations=17).as_dict()
    run_directed('right', arena.look, arena.drive, UGRP1_AXES, result, move=True, start=start,
                 known_doors=(saved,), known_target=saved)
    assert result['status'] == expected
    assert result['selected_door']['observations'] > saved['observations']
    assert not any(phase == 'directed_scan_turn' for _, _, phase in arena.commands)
    distance = (arena.jambs.mean(axis=0) - arena.xy) @ arena.normal
    assert distance == pytest.approx(STAGING if width < .2 else 0., abs=.021)
    assert abs(wrap(angle(arena.normal) - arena.yaw)) <= 4.


def test_resume_stops_when_the_saved_jambs_cannot_be_seen_again():
    arena, result = Arena('right'), {}
    arena.yaw = -80.
    start = dict(x_m=0., y_m=0., yaw_deg=arena.yaw)
    saved = Doorway(arena.jambs, arena.normal, observations=17).as_dict()

    def occluded(pan):
        return dict(arena.look(pan), doors=[])

    with pytest.raises(ValueError, match='not recently confirmed'):
        run_directed('right', occluded, arena.drive, UGRP1_AXES, result, move=True, start=start,
                     known_doors=(saved,), known_target=saved)
    assert not arena.commands
    assert result['selected_door']['observations'] == 17


def test_narrow_door_in_requested_direction_is_found_and_aligned_from_scratch():
    arena, result = Arena('front', door_width=.163), {}
    run_directed('front', arena.look, arena.drive, UGRP1_AXES, result, move=True)
    assert result['status'] == 'aligned_before_narrow_door'
    assert result['doorway_clearance']['estimated_width_m'] == pytest.approx(.163)
    assert result['doorway_clearance']['stop_distance_m'] == STAGING
    assert result['threshold_error']['distance_m'] >= STAGING - .02


def test_required_doorway_line_holds_at_a_confirmed_narrow_door():
    arena, result = Arena('front', door_width=.163), {}
    run_directed('front', arena.look, arena.drive, UGRP1_AXES, result, move=True, require_doorway_line=True)
    assert result['status'] == 'doorway_line_blocked'
    assert result['live_door_confirmed'] and result['selected_door']['observations'] >= 2
    assert result['doorway_clearance']['stop_distance_m'] == 0.
    assert not result['doorway_clearance']['threshold_reachable']
    assert not arena.commands


def test_required_doorway_line_reaches_an_off_axis_right_door():
    arena, result = Arena('right'), {}
    run_directed('right', arena.look, arena.drive, UGRP1_AXES, result, move=True, require_doorway_line=True)
    assert result['status'] == 'on_doorway_line'
    assert result['live_door_confirmed'] and result['doorway_clearance']['threshold_reachable']
    remaining = arena.jambs.mean(axis=0) - arena.xy
    assert 0. <= remaining @ arena.normal <= .02
    assert abs(wrap(angle(arena.normal) - arena.yaw)) <= 4.


def test_observe_reacquires_saved_right_door_without_base_motion():
    arena, result = Arena('right', door_width=.163), {}
    arena.yaw = -80.
    start = dict(x_m=0., y_m=0., yaw_deg=arena.yaw)
    saved = Doorway(arena.jambs, arena.normal, observations=17).as_dict()
    run_directed('right', arena.look, arena.drive, UGRP1_AXES, result, move=False,
                 known_doors=(saved,), known_target=saved, start=start, require_doorway_line=True)
    assert result['status'] == 'observed'
    assert result['live_door_confirmed'] and result['selected_door']['observations'] > 17
    assert not result['doorway_clearance']['threshold_reachable']
    assert not arena.commands


@pytest.mark.parametrize('axes,expected', [(AXES, 'right'), (RAS2_AXES, 'right'), (UGRP1_AXES, 'forward')])
def test_all_rigs_use_their_measured_forward_action(axes, expected):
    arena, result = Arena('right', axes=axes), {}
    run_directed('right', arena.look, arena.drive, axes, result, move=True)
    assert result['status'] == 'on_doorway_line'
    assert any(action == expected and phase == 'directed_threshold' for action, _, phase in arena.commands)


def test_direction_map_rejects_ambiguous_and_merges_reobservations():
    state = DoorMap()
    for side in (-1, 1):
        jambs = np.array([[.55, .16 * side - .14], [.55, .16 * side + .14]])
        state.add_door(Doorway(jambs.copy(), np.array([1., 0.])))
        state.add_door(Doorway(jambs[::-1].copy(), np.array([1., 0.])))
    assert len(state.doors) == 2
    with pytest.raises(ValueError, match='equally close'):
        state.pick('front')
    assert state.pick('back') is None
    assert not step_clear(np.array([[.13, 0.]]), np.array([.03, 0.]))
    # Already 1 mm inside the front safety margin: allow retreating away, still block strafing/advancing.
    assert step_clear(np.array([[.122, 0.]]), np.array([-.04, 0.]))
    assert not step_clear(np.array([[.122, 0.]]), np.array([0., -.04]))
    assert not step_clear(np.array([[.122, 0.]]), np.array([.03, 0.]))


def test_threshold_step_retreats_from_close_wall_before_strafing():
    from directed_door import threshold_step

    state = DoorMap()
    door = Doorway(np.array([[.14, -.16], [.14, -.56]]), np.array([1., 0.]), observations=3)
    wall = np.column_stack((np.full(21, .14), np.linspace(-.16, .4, 21)))
    (action, _), staged = threshold_step(state, door, RAS2_AXES, wall, False)
    assert not staged
    # On ras2, 'left' translates along -X (retreating away from the wall ahead).
    assert action == 'left'


def test_camera_pans_left_toward_center_while_strafing_right_toward_door():
    arena, result = Arena('front', axes=RAS2_AXES), {}
    # Start facing the wall perpendicular to the door, offset 0.35 m to the left of door center.
    arena.normal = np.array([1., 0.])
    arena.jambs = np.array([[.45, -.19], [.45, -.51]])
    arena.segments = [
        np.array([[.45, .40], [.45, -.19]]),
        np.array([[.45, -.51], [.45, -1.0]]),
    ]
    saved = Doorway(arena.jambs, arena.normal, observations=3).as_dict()
    threshold_pans = []
    orig_drive = arena.drive

    def record_drive(action, duration, view, phase):
        if phase == 'directed_threshold':
            threshold_pans.append(view['pan'])
        return orig_drive(action, duration, view, phase)

    run_directed('front', arena.look, record_drive, RAS2_AXES, result, move=True,
                 known_doors=(saved,), known_target=saved)
    assert result['status'] == 'on_doorway_line'
    # Camera starts pointed right at the door (< 1300) and pans left toward 1500 as chassis strafes right.
    assert threshold_pans[0] < 1300
    assert threshold_pans[-1] >= 1450
    assert threshold_pans[-1] > threshold_pans[0]


def test_multiple_green_gaps_are_retained_individually():
    image = np.full((480, 640, 3), (200, 30, 25), dtype=np.uint8)
    for left, right in ((15, 152), (220, 404), (485, 625)):
        image[40:301, left:right] = (70, 140, 30)
    blob = cv2.imencode('.jpg', image)[1].tobytes()
    doors = door_candidates([blob] * 5, TestFloorProjection())
    assert len(doors) == 2
    assert all(math.isclose(door['wall_plane_m'], .35, abs_tol=.01) for door in doors)


@pytest.mark.parametrize('green_seed_on_right,expected', [(True, 1), (False, 0)])
def test_shadowed_green_panel_requires_green_evidence(green_seed_on_right, expected):
    hsv = np.full((480, 640, 3), (12, 55, 175), dtype=np.uint8)
    hsv[35:301, 25:228] = (105, 242, 12)
    hsv[35:170, 25:228] = (73, 246, 12)
    hsv[35:301, 402:610] = (105, 242, 12)
    if green_seed_on_right:
        hsv[35:170, 402:610] = (73, 246, 12)
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    blob = cv2.imencode('.jpg', rgb, [cv2.IMWRITE_JPEG_QUALITY, 100])[1].tobytes()
    assert len(door_candidates([blob] * 5, TestFloorProjection())) == expected


def test_right_search_skips_already_seen_world_angles_and_never_pans_left():
    arena, result = Arena('right'), {}
    survey_pans = []
    survey_world_yaws = []

    def tracking_look(pan):
        view = arena.look(pan)
        survey_pans.append(pan)
        survey_world_yaws.append((arena.yaw, pan, wrap(arena.yaw + (pan - 1500) * .09), bool(view['doors'])))
        return view

    run_directed('right', tracking_look, arena.drive, UGRP1_AXES, result, move=True, search_only=True)
    assert result['status'] == 'door_found'
    # Never pan left of center (> 1500) while searching right.
    assert all(pan <= 1500 for pan in survey_pans)
    # Non-confirmation survey looks should not repeat an already-seen world angle within 15 deg.
    non_confirm = []
    for i, (_, pan, wyaw, has_door) in enumerate(survey_world_yaws):
        if has_door and i > 0 and survey_world_yaws[i - 1][1] == pan:
            continue
        assert all(abs(wrap(wyaw - prev)) > 14.9 for prev in non_confirm)
        non_confirm.append(wyaw)
