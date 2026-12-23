"""Wall-parallel forward driving and measured closure for MasterPi robots."""
import math

import cv2
import numpy as np

from fixed_floor_motion import fixed_floor_pose
from green_wall_mapper import floor_tracks

TARGET_GAP_M = .25
TURN_CLEARANCE_M = .165
CORNER_START_M = .24
FORWARD_BOUND_M_S = .42


def angle(vector):
    return math.degrees(math.atan2(vector[1], vector[0]))


def wrap(degrees):
    return (degrees + 180.) % 360. - 180.


def rotation(degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([[c, -s], [s, c]])


def floor_image(blob, projection):
    image = projection.rectify(cv2.imdecode(np.frombuffer(blob, np.uint8), 1))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (32, 45, 15), (95, 255, 255))
    bottom = np.where(np.any(green, axis=0), 479 - np.argmax(green[::-1] > 0, axis=0), 235)
    # Track below the wall or in the near-ground region of columns that
    # see the floor with no wall above it.
    rows = np.arange(480)[:, None]
    floor = (rows > bottom + 10) & (rows >= 245) & (rows < 465)
    floor[:, :16] = floor[:, 624:] = False
    floor &= hsv[..., 2] > 22
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), np.uint8(floor) * 255


def tracking_support(blob, projection):
    gray, mask = floor_image(blob, projection)
    points = cv2.goodFeaturesToTrack(gray, 250, .012, 6, mask=mask, blockSize=7)
    if points is None or len(points) < 16:
        return 0.
    return cv2.contourArea(cv2.convexHull(points)) * min(len(points), 180)


def ground_pose(before, after, projection):
    inputs = [floor_image(blob, projection) for blob in (before, after)]
    tracked, evidence = floor_tracks(*[frame[0] for frame in inputs], *[frame[1] for frame in inputs],
                                    min_tracks=16, min_hull=1000)
    if tracked is None:
        return None, evidence
    height = projection.origin[2]
    pose, fit = fixed_floor_pose(tracked[1], tracked[2], projection.K, projection.axes, projection.origin / height,
                                 error_limit=.026, scale_tolerance=.08, min_tracks=16, min_hull=.009)
    if pose is None:
        return None, fit
    return (np.array([pose['x'], pose['y']]) * height, pose['yaw_deg']), fit


def wall_turn(before, after, sign, *, allow_single=False):
    """Recover a small turn from repeat wall lines if floor texture is weak."""
    matches = []
    for old in before:
        for new in after:
            normal = np.asarray(old['toward'])
            yaw = wrap(angle(normal) - angle(new['toward']))
            delta = old['wall_plane_m'] - new['wall_plane_m']
            if 2. <= yaw * sign <= 13. and abs(delta) < .025:
                matches.append((normal, delta, yaw))
    for i, (normal, delta, yaw) in enumerate(matches):
        for other, other_delta, other_yaw in matches[i+1:]:
            if abs(normal @ other) > .55 or abs(yaw - other_yaw) > 3.:
                continue
            shift = np.linalg.solve(np.array([normal, other]), [delta, other_delta])
            if np.linalg.norm(shift) <= .025:
                return (shift, (yaw + other_yaw) / 2.), dict(reason='two_wall_turn')
    if allow_single and len(matches) == 1:
        normal, delta, yaw = matches[0]
        return (normal * delta, yaw), dict(reason='one_wall_initial_alignment')
    return None, dict(reason='wall_turn_not_verified')


def bearing_turn(before, after, projection, sign):
    """Verify yaw from calibrated image bearings when planar tracking is weak."""
    images = [projection.rectify(cv2.imdecode(np.frombuffer(blob, np.uint8), 1)) for blob in (before, after)]
    gray = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in images]
    mask = np.uint8(gray[0] > 20) * 255
    mask = cv2.erode(mask, np.ones((21, 21), np.uint8))
    points = cv2.goodFeaturesToTrack(gray[0], 450, .008, 6, mask=mask)
    if points is None or len(points) < 20:
        return None
    moved, valid, _ = cv2.calcOpticalFlowPyrLK(*gray, points, None, winSize=(25, 25), maxLevel=3)
    if moved is None:
        return None
    returned, reverse, _ = cv2.calcOpticalFlowPyrLK(gray[1], gray[0], moved, None, winSize=(25, 25), maxLevel=3)
    if returned is None:
        return None
    p, q = points[:, 0], moved[:, 0]
    keep = ((valid[:, 0] > 0) & (reverse[:, 0] > 0) & (np.linalg.norm(returned[:, 0] - p, axis=1) < .85)
            & (q[:, 0] > 12) & (q[:, 0] < 628) & (q[:, 1] > 12) & (q[:, 1] < 468))
    p, q = p[keep], q[keep]
    inverse = np.linalg.inv(projection.K).T @ projection.axes.T
    rays = [np.column_stack((xy, np.ones(len(xy)))) @ inverse for xy in (p, q)]
    bearings = [np.degrees(np.arctan2(ray[:, 1], ray[:, 0])) for ray in rays]
    changes = (bearings[0] - bearings[1] + 180.) % 360. - 180.
    if len(changes) < 20:
        return None
    yaw = float(np.median(changes))
    agreed = abs(changes - yaw) < 2.5
    support = np.count_nonzero(agreed)
    if (not 1.25 <= yaw * sign <= 11. or support < max(16, .62 * len(changes))
            or cv2.contourArea(cv2.convexHull(p[agreed])) < 1700):
        return None
    return (np.zeros(2), yaw), dict(reason='camera_bearing_turn', inliers=int(support))


def joins(side, front):
    """Both observed wall segments must extend to the same nearby corner."""
    n_side, n_front = np.asarray(side['toward']), np.asarray(front['toward'])
    if abs(n_side @ n_front) > .35:
        return False
    point = np.linalg.solve(np.array([n_side, n_front]), [side['wall_plane_m'], front['wall_plane_m']])
    for wall, normal in ((side, n_side), (front, n_front)):
        along = float(np.array([-normal[1], normal[0]]) @ point)
        lo, hi = wall['span_m']
        if not lo - .14 <= along <= hi + .14:
            return False
    return True


def segment_range(wall):
    lo, hi = wall['span_m']
    near = np.clip(0., lo - .045, hi + .045)
    return math.hypot(wall['wall_plane_m'], near)


def crosses_corridor(wall):
    normal = np.asarray(wall['toward'])
    tangent = np.array([-normal[1], normal[0]])
    lateral = [wall['wall_plane_m'] * normal[1] + tangent[1] * along for along in wall['span_m']]
    return min(lateral) < .15 and max(lateral) > -.15


class Perimeter:
    """Keep the same wall on one side and follow each confirmed inside corner."""
    def __init__(self, side=-1, *, forward_action='right'):
        self.side = side
        self.forward_action = forward_action
        self.xy = np.zeros(2)
        self.yaw = 0.
        self.travel = 0.
        self.anchor = None
        self.corners = 0
        self.target = None
        self.turning_corner = False
        self.bearing_only_turns = 0
        self.side_wall = None
        self.aligned = False

    def update(self, delta, yaw):
        self.xy += rotation(self.yaw) @ delta
        self.yaw += yaw
        self.travel += float(np.linalg.norm(delta))

    def closed(self):
        if self.anchor is None or self.corners < 3 or self.bearing_only_turns > 6:
            return False
        xy, yaw, travel = self.anchor
        return (315. <= -self.side * (self.yaw - yaw) <= 405.
                and np.linalg.norm(self.xy - xy) <= .16
                and self.travel - travel >= .75)

    def steering(self, heading, phase):
        return ('rotate-left' if heading > 0 else 'rotate-right',
                min(.075, max(.045, (abs(heading) - 2.) / 108.)), phase)

    def plan(self, walls, obstacles, front_visible):
        if not walls:
            raise ValueError('no supported wall floor line for perimeter tracking')
        walls = [wall for wall in walls if wall['wall_plane_m'] <= .80]
        side = [wall for wall in walls if self.side * wall['toward'][1] > .75]
        forward = [wall for wall in walls if wall['toward'][0] > .75]
        nearest = min(map(segment_range, walls), default=0.)
        forward_wall = min((wall for wall in forward if crosses_corridor(wall)),
                           key=lambda wall: wall['wall_plane_m'], default=None)
        side_wall = min(side, key=lambda wall: wall['wall_plane_m'], default=None)

        if self.target is None and not self.aligned:
            starting = [wall for wall in walls if wall['wall_plane_m'] >= TURN_CLEARANCE_M]
            wall = min(starting, key=segment_range, default=None)
            if wall is None:
                raise ValueError('no starting wall with verified chassis clearance')
            self.target = self.yaw + wrap(angle(wall['toward']) - 90 * self.side)

        if self.target is not None:
            error = wrap(self.target - self.yaw)
            if abs(error) > 8.:
                self.require_turn_clearance(nearest, obstacles)
                return self.steering(error, 'perimeter_corner' if self.turning_corner else 'perimeter_align')
            if side_wall is None:
                raise ValueError('the next wall was not visible after turning')
            self.corners += int(self.turning_corner)
            self.aligned = True
            self.target, self.turning_corner = None, False

        if side_wall is None:
            raise ValueError('the tracked side wall is no longer visible')
        self.side_wall = side_wall
        if self.anchor is None:
            self.anchor = (self.xy.copy(), self.yaw, self.travel)
        if self.closed():
            return None
        corners = [(other, ahead) for other in side for ahead in forward
                   if ahead['wall_plane_m'] <= CORNER_START_M and joins(other, ahead)]
        corner = min(corners, key=lambda pair: pair[1]['wall_plane_m'], default=None)
        if corner is not None:
            self.require_turn_clearance(nearest, obstacles)
            error = wrap(angle(corner[1]['toward']) - 90 * self.side)
            self.target = self.yaw + error
            self.turning_corner = True
            return self.steering(error, 'perimeter_corner')
        if forward_wall is not None and forward_wall['wall_plane_m'] <= CORNER_START_M:
            raise ValueError('forward wall does not join the tracked side wall')

        distance = side_wall['wall_plane_m']
        if distance < .15:
            raise ValueError('side wall is inside the chassis clearance')
        tangent_error = wrap(angle(side_wall['toward']) - 90 * self.side)
        correction = np.clip(105. * (distance - TARGET_GAP_M), -11., 11.)
        heading = tangent_error + self.side * correction
        if abs(heading) > (5. if distance < .20 else 9.):
            self.require_turn_clearance(nearest, obstacles)
            return self.steering(heading, 'perimeter_steer')

        if not front_visible:
            raise ValueError('front travel corridor is outside the camera view')
        travel = .080
        for wall in walls:
            nx, ny = wall['toward']
            clearance = abs(nx) * .095 + abs(ny) * .081 + .040
            if nx > .10 and crosses_corridor(wall):
                if wall is forward_wall:
                    clearance = max(clearance, CORNER_START_M - .040)
                travel = min(travel, (wall['wall_plane_m'] - clearance) / nx)
        for x, y in obstacles:
            if abs(y) <= .115 and x > -.075:
                travel = min(travel, x - .127)
        if travel < .025:
            raise ValueError('no clear forward corridor beside the wall')
        return self.forward_action, min(.19, travel / FORWARD_BOUND_M_S), 'perimeter_forward'

    @staticmethod
    def require_turn_clearance(nearest, obstacles):
        if nearest < TURN_CLEARANCE_M or any(np.linalg.norm(point) < TURN_CLEARANCE_M for point in obstacles):
            raise ValueError('clearance is insufficient for chassis rotation')
