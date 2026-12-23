"""Geometry and control for selecting a doorway in the starting body frame."""
from dataclasses import dataclass, field
import math

import numpy as np

from ras2_wall_perimeter import angle, rotation, wrap

DIRECTIONS = {'front': 0., 'left': 90., 'back': 180., 'right': -90.}
HALF_LENGTH = .095
HALF_WIDTH = .081
MARGIN = .028
STAGING = .25
MIN_WALL_CLEARANCE = .21
POSITION_TOL = .020
LATERAL_TOL = .022
MIN_LATERAL_TOL = .012
YAW_TOL = 4.
MAX_RANGE = 1.5
PAN_DEG_PER_PWM = 180. / 2000.
SEEN_VIEW_TOL_DEG = 15.
SEEN_MOVE_TOL_M = .08


def pan_angle(pan):
    """Camera pan offset in degrees relative to the chassis heading."""
    return (pan - 1500) * PAN_DEG_PER_PWM


@dataclass
class Doorway:
    jambs: np.ndarray
    toward: np.ndarray
    observations: int = 1

    @property
    def center(self):
        return self.jambs.mean(axis=0)

    @property
    def width(self):
        return float(np.linalg.norm(self.jambs[1] - self.jambs[0]))

    @property
    def tangent(self):
        return np.array([-self.toward[1], self.toward[0]])

    def as_dict(self):
        return dict(jambs=self.jambs.tolist(), center=self.center.tolist(), toward=self.toward.tolist(),
                    width_m=self.width, observations=self.observations)

    @classmethod
    def from_dict(cls, door):
        return cls(np.array(door['jambs'], dtype=float), np.array(door['toward'], dtype=float), door['observations'])


def doorway_clearance(door):
    """Allow for the projected chassis width anywhere in the permitted yaw error."""
    yaw = math.radians(YAW_TOL)
    half_width_at_yaw = HALF_WIDTH * math.cos(yaw) + HALF_LENGTH * math.sin(yaw)
    lateral_room = door.width / 2 - half_width_at_yaw - MARGIN
    return lateral_room, 2 * (half_width_at_yaw + MARGIN + MIN_LATERAL_TOL)


def clearance_report(door, stop_distance=0.):
    lateral_room, required_width = doorway_clearance(door)
    return dict(estimated_width_m=door.width, required_width_m=required_width, stop_distance_m=stop_distance,
                threshold_reachable=lateral_room >= MIN_LATERAL_TOL)


def scan_headings(direction):
    if direction == 'right':
        return (0., -45., -90., -135., -180.)
    if direction == 'left':
        return (0., 45., 90., 135., 180.)
    center = DIRECTIONS[direction]
    return tuple(wrap(center + offset) for offset in (0., -36., 36.))


def sector_error(direction, point):
    bearing = abs(wrap(angle(point) - DIRECTIONS[direction]))
    return bearing, 90. if direction in ('left', 'right') else 45.


def matching(door, other):
    if door.toward @ other.toward < .94:
        return False
    gap = min(np.max(np.linalg.norm(door.jambs - ends, axis=1))
              for ends in (other.jambs, other.jambs[::-1]))
    if gap <= .10:
        return True
    center_delta = other.center - door.center
    return (np.linalg.norm(center_delta) <= .12
            and abs(float(center_delta @ door.toward)) <= .065)


@dataclass
class DoorMap:
    xy: np.ndarray = field(default_factory=lambda: np.zeros(2))
    yaw: float = 0.
    doors: list = field(default_factory=list)
    walls: list = field(default_factory=list)
    walked_m: float = 0.

    def advance(self, delta, yaw):
        self.xy += rotation(self.yaw) @ delta
        self.yaw = wrap(self.yaw + yaw)
        self.walked_m += float(np.linalg.norm(delta))

    def point(self, xy):
        return np.asarray(xy) @ rotation(self.yaw).T + self.xy

    def add_wall(self, wall):
        normal = np.asarray(wall['toward'])
        tangent = np.array([-normal[1], normal[0]])
        a, b = wall['span_m']
        segment = self.point(wall['wall_plane_m'] * normal + np.array([a, b])[:, None] * tangent)
        self.walls.append(segment)

    def locate(self, sample):
        return Doorway(self.point(sample['jambs']), rotation(self.yaw) @ sample['toward'])

    def add_door(self, door):
        for old in self.doors:
            if matching(old, door):
                ends = door.jambs
                if np.linalg.norm(old.jambs - ends[::-1]) < np.linalg.norm(old.jambs - ends):
                    ends = ends[::-1]
                old.jambs += (ends - old.jambs) / (old.observations + 1)
                edge = old.jambs[1] - old.jambs[0]
                normal = np.array([-edge[1], edge[0]]) / np.linalg.norm(edge)
                old.toward = normal if normal @ old.toward >= 0. else -normal
                old.observations += 1
                return
        self.doors.append(door)

    def pick(self, direction, *, search_only=False):
        candidates = []
        for door in self.doors:
            bearing, sector = sector_error(direction, door.center)
            if (door.observations >= 2 and bearing <= sector + 1.e-8
                    and np.linalg.norm(door.center) <= MAX_RANGE and door.width >= .05):
                candidates.append((bearing, np.linalg.norm(door.center), door))
        if not candidates:
            return None
        candidates.sort(key=lambda candidate: candidate[:2])
        if len(candidates) > 1 and not search_only:
            first, second = candidates[:2]
            if abs(first[0] - second[0]) < 5. and abs(first[1] - second[1]) < .10:
                raise ValueError('two confirmed doorways are equally close to the requested direction')
        return candidates[0][2]

    def barriers(self, door=None):
        points = []
        for a, b in self.walls:
            steps = max(2, int(np.ceil(np.linalg.norm(b - a) / .012)) + 1)
            line = np.linspace(a, b, steps)
            if door is not None:
                delta = line - door.center
                gap = (abs(delta @ door.toward) < .035) & (abs(delta @ door.tangent) < door.width / 2 - .008)
                line = line[~gap]
            points.extend(line)
        if door is not None:
            points.extend(door.jambs)
        return np.asarray(points, dtype=float).reshape(-1, 2)


def step_clear(local_points, delta):
    """Test the body rectangle swept by a translation or the turning circle."""
    if not len(local_points):
        return True
    if delta is None:
        radius = np.hypot(HALF_LENGTH, HALF_WIDTH) + MARGIN
        return bool(np.all(np.linalg.norm(local_points, axis=1) >= radius))
    bounds = np.array([HALF_LENGTH, HALF_WIDTH]) + MARGIN
    lo, hi = np.minimum(delta, 0.) - bounds, np.maximum(delta, 0.) + bounds
    swept = np.all((lo < local_points) & (local_points < hi), axis=1)
    if not np.any(swept):
        return True
    already = np.all(np.abs(local_points) < bounds, axis=1)
    if np.any(swept & ~already):
        return False
    after = local_points[swept] - delta
    return bool(np.all((after @ delta <= 0.) & (
        np.max(np.abs(after) - bounds, axis=1) > np.max(np.abs(local_points[swept]) - bounds, axis=1) + .004
    )))


def turn_step(error, minimum=.035):
    return ('rotate-left' if error > 0 else 'rotate-right', min(.075, max(minimum, abs(error) / 125.)))


def turn_clear(local_points, action, duration):
    """Check the short turn's rectangular sweep with allowance for wheel drift."""
    sign = 1. if action == 'rotate-left' else -1.
    bounds = np.array([HALF_LENGTH, HALF_WIDTH]) + MARGIN + .010
    for yaw in np.linspace(0., sign * 125. * duration, 6):
        if np.any(np.all(np.abs(local_points @ rotation(yaw)) < bounds, axis=1)):
            return False
    return True


def recenter_step(local_points, axes):
    """Pick a short, clear step that increases clearance from the nearest wall."""
    if not len(local_points):
        return None
    clearance = np.min(np.linalg.norm(local_points, axis=1))
    choices = []
    for action, (x, y, _, speed_bound) in axes.items():
        duration = min(.075, .032 / speed_bound)
        delta = np.array([x, y]) * speed_bound * duration
        if not step_clear(local_points, delta):
            continue
        improved = np.min(np.linalg.norm(local_points - delta, axis=1)) - clearance
        if improved >= .012:
            choices.append((improved, action, duration))
    if choices:
        _, action, duration = max(choices)
        return action, duration
    return None


def threshold_step(state, door, axes, points, staged, *, stop_distance=0., lateral_tol=LATERAL_TOL,
                   turn_minimum=.035):
    """Align on the room side, then stop the chassis center at the wall line."""
    rotation_body = rotation(state.yaw)
    normal, tangent = door.toward, door.tangent
    remaining = door.center - state.xy
    distance, lateral = remaining @ normal, remaining @ tangent
    yaw_error = wrap(angle(normal) - state.yaw)
    local_points = (np.asarray(points).reshape(-1, 2) - state.xy) @ rotation_body
    if distance < -.008:
        raise ValueError('the estimated chassis center passed the doorway line')
    if abs(yaw_error) > YAW_TOL - 1.e-6:
        turn = turn_step(yaw_error, turn_minimum)
        if turn_clear(local_points, *turn):
            return turn, staged
        # A wider rotation may be possible after retreating away from the wall.
        staged = False
    elif abs(lateral) <= lateral_tol and abs(distance - stop_distance) <= POSITION_TOL:
        return None, staged
    elif abs(lateral) <= lateral_tol and distance <= STAGING + .025:
        staged = True

    target = door.center - (stop_distance if staged else STAGING) * normal
    remaining = (target - state.xy) @ rotation_body
    too_close = not staged and distance < MIN_WALL_CLEARANCE
    choices = []
    retreat_choices = []
    max_step_s = .12 if staged else .22
    for action, (x, y, _, speed_bound) in axes.items():
        axis = np.array([x, y])
        gain = float(axis @ remaining)
        if gain <= .011:
            continue
        along_normal = float((rotation_body @ axis) @ normal)
        stride = min(max_step_s * speed_bound, gain)
        if along_normal > 0:
            stride = min(stride, (distance - stop_distance - .003) / along_normal)
            if not staged and distance < STAGING:
                continue
        if staged and stop_distance == 0.:
            if abs(yaw_error) > YAW_TOL:
                continue
            if (abs(lateral) > lateral_tol and x != 0.) or (abs(lateral) <= lateral_tol and x != 1.):
                continue
        if stride < .011 or not step_clear(local_points, stride * axis):
            continue
        error = float(np.linalg.norm(remaining - stride * axis))
        option = (error, action, stride / speed_bound)
        choices.append(option)
        if too_close and along_normal < -.5:
            retreat_choices.append(option)
    if retreat_choices:
        _, action, duration = min(retreat_choices)
        return (action, duration), staged
    if not choices:
        raise ValueError('no clear step toward the threshold')
    _, action, duration = min(choices)
    return (action, duration), staged


def run_directed(direction, look, drive_and_measure, axes, result, *, move, search_only=False,
                 start=None, recenter=False, scan_pulse_min=.035, known_doors=(), known_target=None,
                 require_doorway_line=False):
    """Run the same observation, mapping and movement loop for all directions."""
    state = DoorMap() if start is None else DoorMap(xy=np.array([start['x_m'], start['y_m']]), yaw=start['yaw_deg'])
    for door in known_doors:
        state.doors.append(Doorway.from_dict(door))
    saved_support = {id(door): door.observations for door in state.doors}
    result.update(mode='directed_door', direction=direction, map_frame='starting_body',
                  door_candidates=[], mapped_walls=[], route=[], surveyed_headings_deg=[],
                  live_door_confirmed=False)
    target = None
    if known_target is not None:
        reference = Doorway.from_dict(known_target)
        target = next((door for door in state.doors if matching(door, reference)), None)
        if target is None or target.observations < 2:
            raise ValueError('the saved doorway is not a confirmed map landmark')
        error, sector = sector_error(direction, target.center)
        if error > sector or np.linalg.norm(target.center) > MAX_RANGE:
            raise ValueError('the saved doorway is outside the requested search sector or range')
        result['selected_door'] = target.as_dict()
    last_seen_travel = None
    seen_views = []
    pan_for_search = {
        'front': (1500, 1256, 1744, 1100, 1900),
        'right': (1500, 1256, 950),
        'left': (1500, 1744, 2050),
        'back': (1500, 1100, 1900),
    }
    heading_pans = {
        'front': (1500, 1256, 1744, 950, 2050),
        'right': (1500, 1256, 950),
        'left': (1500, 1744, 2050),
        'back': (1500, 1256, 1744, 950, 2050),
    }

    def view_yaw(pan):
        return wrap(state.yaw + pan_angle(pan))

    def already_seen(pan):
        heading = view_yaw(pan)
        return any(np.linalg.norm(state.xy - xy) <= SEEN_MOVE_TOL_M
                   and abs(wrap(heading - yaw)) <= SEEN_VIEW_TOL_DEG
                   for xy, yaw in seen_views)

    def needs_confirmation(view):
        return any(known.observations == 1 and matching(known, state.locate(sample))
                   for sample in view['doors'] for known in state.doors)

    def record(view):
        nonlocal last_seen_travel
        seen_views.append((state.xy.copy(), view_yaw(view['pan'])))
        for wall in view['walls']:
            state.add_wall(wall)
        for sample in view['doors']:
            observed = state.locate(sample)
            state.add_door(observed)
            if target is not None and matching(target, observed):
                last_seen_travel = state.walked_m
                result['live_door_confirmed'] = True
                result['selected_door'] = target.as_dict()
        result['mapped_walls'] = [wall.tolist() for wall in state.walls]
        result['door_candidates'] = [door.as_dict() for door in state.doors]
        if search_only:
            confirmed = state.pick(direction, search_only=True)
            if confirmed is not None:
                saved = saved_support.get(id(confirmed), 0)
                result['live_door_confirmed'] = confirmed.observations > saved
                result['selected_door'] = confirmed.as_dict()
        return state.point(np.asarray(view['obstacles'], dtype=float).reshape(-1, 2))

    def survey(pans, *, confirm=False, skip_seen=False):
        views, obstacles = [], []
        for pan in pans:
            if skip_seen and already_seen(pan):
                continue
            view = look(pan)
            views.append(view)
            obstacles.append(record(view))
        if confirm:
            for view in views.copy():
                if needs_confirmation(view):
                    repeated = look(view['pan'])
                    views.append(repeated)
                    obstacles.append(record(repeated))
        merged = np.concatenate(obstacles) if obstacles else np.empty((0, 2), dtype=float)
        return views, merged

    def execute(action, duration, view, phase, *, confirm=False):
        delta, yaw, after = drive_and_measure(action, duration, view, phase)
        state.advance(delta, yaw)
        result['route'].append(dict(x_m=float(state.xy[0]), y_m=float(state.xy[1]),
                                    yaw_deg=state.yaw, phase=phase))
        obstacles = record(after)
        if confirm and needs_confirmation(after):
            repeated = look(after['pan'])
            more = record(repeated)
            obstacles = np.concatenate((obstacles, more)) if len(more) else obstacles
            after = repeated
        return after, obstacles

    def pan_at(door):
        local = (door.center - state.xy) @ rotation(state.yaw)
        return int(np.clip(round(1500 + 2000 / 180 * angle(local)), 950, 2050))

    pans = pan_for_search[direction]
    if target is not None:
        pans = tuple(dict.fromkeys((pan_at(target), *pans)))
    views, obstacles = survey(pans, confirm=True, skip_seen=target is None)
    result['surveyed_headings_deg'].append(state.yaw)
    if not move:
        found = target if target is not None else state.pick(direction, search_only=True)
        if found is not None:
            result['selected_door'] = found.as_dict()
            result['live_door_confirmed'] |= target is None
            result['doorway_clearance'] = clearance_report(found)
        result['status'] = 'observed'
        return

    # If the chassis starts crowded against a nearby wall, back away first so
    # both door jambs and turn clearance are visible.
    if target is None and not search_only:
        for _ in range(4):
            barriers = np.concatenate((state.barriers(), obstacles))
            if not len(barriers):
                break
            local = (barriers - state.xy) @ rotation(state.yaw)
            front = local[(local[:, 0] > 0.) & (abs(local[:, 1]) <= HALF_WIDTH + MARGIN)]
            if not len(front) or float(np.min(front[:, 0])) >= MIN_WALL_CLEARANCE:
                break
            retreat = recenter_step(local, axes)
            if retreat is None:
                break
            source = max(views, key=lambda view: view['tracking_support'])
            latest, obstacles = execute(*retreat, source, 'directed_initial_retreat', confirm=True)
            views = [latest]
            fresh_views, fresh_obstacles = survey(pan_for_search[direction], confirm=True, skip_seen=True)
            if fresh_views:
                views = fresh_views
                obstacles = np.concatenate((obstacles, fresh_obstacles)) if len(fresh_obstacles) else obstacles

    def matches_requested_wall(door):
        return (door is not None and (
            abs(wrap(angle(door.center) - DIRECTIONS[direction])) <= 18.
            or abs(wrap(angle(door.toward) - DIRECTIONS[direction])) <= 35.
        ))

    recenter_count = 0

    def scan_turn(heading, views, obstacles, *, stop_on_door=False):
        nonlocal recenter_count
        for _ in range(44):
            error = wrap(heading - state.yaw)
            if abs(error) <= 6.:
                return views, obstacles
            barriers = np.concatenate((state.barriers(), obstacles))
            local = (barriers - state.xy) @ rotation(state.yaw)
            if not state.walls and not result['route']:
                raise ValueError('no mapped wall from which to start the search turn')
            action, duration = turn_step(error, scan_pulse_min)
            if not turn_clear(local, action, duration):
                recovery = None
                if recenter and recenter_count < 12:
                    fresh_views, fresh_obstacles = survey((1500, 1256, 1744, 950, 2050), skip_seen=True)
                    if fresh_views:
                        views = fresh_views
                        obstacles = np.concatenate((obstacles, fresh_obstacles)) if len(fresh_obstacles) else obstacles
                    local = (np.concatenate((state.barriers(), obstacles)) - state.xy) @ rotation(state.yaw)
                    if not turn_clear(local, action, duration):
                        recovery = recenter_step(local, axes)
                    else:
                        continue
                if recovery is None:
                    result['nearest_turn_obstruction_m'] = float(np.min(np.linalg.norm(local, axis=1)))
                    raise ValueError('obstruction in the chassis sweep during door search')
                source = max(views, key=lambda view: view['tracking_support'])
                latest, obstacles = execute(*recovery, source, 'directed_scan_recenter', confirm=True)
                views = [latest]
                recenter_count += 1
                continue
            source = max(views, key=lambda view: view['tracking_support'])
            latest, obstacles = execute(action, duration, source, 'directed_scan_turn', confirm=True)
            views = [latest]
            if stop_on_door:
                found = state.pick(direction, search_only=search_only)
                if matches_requested_wall(found):
                    return views, obstacles
        raise ValueError('camera motion did not reach the requested scan heading')

    if target is None:
        sweep_half = search_only and direction in ('right', 'left')
        candidate = state.pick(direction, search_only=search_only)
        for heading in scan_headings(direction):
            if not sweep_half and matches_requested_wall(candidate):
                break
            if start is not None and sweep_half and abs(heading) <= abs(start['yaw_deg']):
                continue
            if candidate is not None:
                result['selected_door'] = candidate.as_dict()
            views, obstacles = scan_turn(heading, views, obstacles, stop_on_door=not sweep_half)
            candidate = state.pick(direction, search_only=search_only)
            if not sweep_half and matches_requested_wall(candidate):
                if abs(wrap(state.yaw - result['surveyed_headings_deg'][-1])) > 1.:
                    result['surveyed_headings_deg'].append(state.yaw)
                break
            fresh_views, fresh_obstacles = survey(heading_pans[direction], confirm=True, skip_seen=True)
            if fresh_views:
                views = fresh_views
                obstacles = fresh_obstacles
            if abs(wrap(state.yaw - result['surveyed_headings_deg'][-1])) > 1.:
                result['surveyed_headings_deg'].append(state.yaw)
            candidate = state.pick(direction, search_only=search_only)
        if candidate is None:
            raise ValueError('no confirmed doorway in the requested starting direction')
        target = candidate
    result['selected_door'] = target.as_dict()
    if search_only:
        result['status'] = 'door_found'
        return
    # Reconfirm the selected opening after the search and before leaving its staging area.
    for view in views:
        if any(matching(target, state.locate(sample)) for sample in view['doors']):
            last_seen_travel = state.walked_m
            result['live_door_confirmed'] = True
            break

    staged = False
    stop_distance = 0.
    for attempt in range(120):
        look_at = 1500 if staged else pan_at(target)
        current_view = views[-1] if views else None
        # Keep the camera fixated on the doorway center: as the chassis moves right,
        # pan_at(target) shifts smoothly left toward 1500 so the doorway stays centered.
        if (current_view is None or last_seen_travel is None
                or abs(current_view['pan'] - look_at) >= 40
                or (attempt % 4 == 0 and state.walked_m - last_seen_travel > .12)):
            views, obstacles = survey((look_at,))
            if not staged and abs(look_at - 1500) > 160 and attempt % 4 == 0:
                front_views, front_obstacles = survey((1500,))
                if len(front_obstacles):
                    obstacles = np.concatenate((obstacles, front_obstacles)) if len(obstacles) else front_obstacles
                # Keep the door-fixated view last so execution stays locked on the door.
                views = [*front_views, *views]
        points = np.concatenate((state.barriers(target), obstacles))
        lateral_room, _ = doorway_clearance(target)
        if last_seen_travel is None or state.walked_m - last_seen_travel > .32:
            raise ValueError('selected doorway was not recently confirmed within the odometry limit')
        if lateral_room < MIN_LATERAL_TOL and not require_doorway_line:
            stop_distance = STAGING
        lateral_tol = LATERAL_TOL if stop_distance else min(LATERAL_TOL, lateral_room)
        result['doorway_clearance'] = clearance_report(target, stop_distance)
        remaining = target.center - state.xy
        result['threshold_error'] = dict(distance_m=float(remaining @ target.toward),
                                         lateral_m=float(remaining @ target.tangent),
                                         heading_deg=wrap(angle(target.toward) - state.yaw))
        if require_doorway_line and lateral_room < MIN_LATERAL_TOL:
            result.update(status='doorway_line_blocked', reason='insufficient measured clearance at the selected doorway')
            return
        command, staged = threshold_step(state, target, axes, points, staged,
                                         stop_distance=stop_distance, lateral_tol=lateral_tol,
                                         turn_minimum=scan_pulse_min)
        if command is None:
            result['status'] = 'aligned_before_narrow_door' if stop_distance else 'on_doorway_line'
            return
        action, duration = command
        source = views[-1] if views and views[-1]['tracking_support'] > 0. else max(views, key=lambda view: view['tracking_support'])
        latest, obstacles = execute(action, duration, source, 'directed_threshold')
        views = [latest]
    raise ValueError('movement limit reached before the chassis reached the doorway line')
