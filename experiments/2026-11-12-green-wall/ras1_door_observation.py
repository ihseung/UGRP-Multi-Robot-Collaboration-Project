"""Door jamb observations from the stopped ras1 wrist camera."""
import math

import cv2
import numpy as np

from green_wall_mapper import axes_for_floor_normal, camera_geometry

GREEN_LOWER = (32, 45, 15)
GREEN_UPPER = (95, 255, 255)


def directed_wall_masks(hsv, near=False):
    """A dark blue-green region contributes only through a green-seeded panel."""
    green = cv2.inRange(hsv, GREEN_LOWER, GREEN_UPPER)
    teal_green = cv2.inRange(hsv, (85, 110, 12), (108, 255, 220))
    low_light_green = cv2.inRange(hsv, (48, 110, 5), (91, 255, 27))
    seed = cv2.bitwise_or(cv2.bitwise_or(green, teal_green), low_light_green)
    shadow = cv2.inRange(hsv, (86, 95, 4), (122 if near else 115, 255, 52))
    return seed, shadow


class CameraProjection:
    def __init__(self, lens, pose, mounting=camera_geometry, *, rectified_scale=1.):
        model = lens.get('model', 'opencv_fisheye')
        self.use_raw = model == 'opencv_fisheye' and pose[3] == 500 and rectified_scale == 1.
        self.K = np.asarray(lens['K'], dtype=float)
        self.D = np.asarray(lens['D'], dtype=float)
        if self.K.shape != (3, 3) or not np.isfinite(self.K).all() or not np.isfinite(self.D).all():
            raise ValueError('invalid lens calibration')
        raw_intrinsics = self.K.copy()
        self.K[0, 0] *= rectified_scale
        self.K[1, 1] *= rectified_scale
        self.origin, self.axes = mounting(pose)
        if self.origin[2] <= 0:
            raise ValueError('camera height is invalid for this posture')
        if model == 'opencv_fisheye':
            self.maps = cv2.fisheye.initUndistortRectifyMap(
                raw_intrinsics, self.D, np.eye(3), self.K, (640, 480), cv2.CV_32FC1,
            )
        elif model == 'opencv_pinhole':
            self.maps = cv2.initUndistortRectifyMap(raw_intrinsics, self.D, None, self.K, (640, 480), cv2.CV_32FC1)
        else:
            raise ValueError('unknown lens model')
        if 'floor_normal_camera' in lens:
            fitted = lens['pose']
            for joint in (4, 5):
                if pose[joint] != fitted[str(joint)]:
                    raise ValueError('floor profile posture differs from the camera posture')
            if pose[3] != fitted['3'] and (pose[3] not in (500, 650) or pose[6] != 1500):
                raise ValueError('floor profile has no model for this wrist posture')
            reference = dict(pose)
            reference[3] = fitted['3']
            _, reference_axes = mounting(reference)
            yaw = math.atan2(reference_axes[1, 2], reference_axes[0, 2])
            c, s = math.cos(yaw), math.sin(yaw)
            fitted_axes = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]) @ axes_for_floor_normal(
                lens['floor_normal_camera'],
            )
            self.axes = fitted_axes @ reference_axes.T @ self.axes

    def rectify(self, image):
        return cv2.remap(image, *self.maps, cv2.INTER_LINEAR)

    def camera_extrinsics(self, _posture):
        return self.origin, self.axes.T

    def ground_pixels(self, points):
        ground = np.column_stack((points, np.zeros(len(points))))
        camera = (ground - self.origin) @ self.axes
        if np.any(camera[:, 2] <= 0):
            return None
        homogeneous = camera @ self.K.T
        return homogeneous[:, :2] / homogeneous[:, 2, None]

    def floor_contacts(self, pixels):
        rays = np.column_stack((pixels, np.ones(len(pixels)))) @ np.linalg.inv(self.K).T @ self.axes.T
        visible = rays[:, 2] < -.20
        points = self.origin[:2] - self.origin[2] * rays[visible, :2] / rays[visible, 2, None]
        return points, visible


def wall_contacts(image, coverage=None):
    """Find green-to-floor transitions without assuming a gray floor."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, GREEN_LOWER, GREEN_UPPER) > 0
    closed = cv2.morphologyEx(np.uint8(green), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contacts = []
    for x in range(16, 624, 5):
        rows = np.flatnonzero(closed[:, x])
        if len(rows) < 18:
            continue
        y = int(rows[-1])
        if (25 < y < 442 and green[y-17:y-2, x].mean() >= .75
                and green[y+3:y+15, x].mean() <= .15
                and (coverage is None or coverage[y+3:y+15, x].all())):
            contacts.append((x, y))
    return np.asarray(contacts, dtype=float).reshape(-1, 2)


def wall_lines(blobs, projection, limit=1):
    """Fit one or more green wall floor lines with support in three frames."""
    frames = []
    maps = getattr(projection, 'maps', None)
    coverage = None if maps is None else ((maps[0] >= 0) & (maps[0] < 639) & (maps[1] >= 0) & (maps[1] < 479))
    for blob in blobs:
        rgb = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
        if rgb is None or rgb.shape != (480, 640, 3):
            raise ValueError('expected a 640x480 camera image')
        rectified = projection.rectify(rgb)
        contact = wall_contacts(rectified, coverage)
        xy, _ = projection.floor_contacts(contact)
        xy = xy[np.linalg.norm(xy, axis=1) < 1.1]
        if len(xy) >= 8:
            frames.append(xy)
    if len(frames) < 3:
        raise ValueError('wall floor contact was not visible in three frames')

    lines = []
    for _ in range(limit):
        xy = np.concatenate(frames)
        sample = xy[::max(1, len(xy) // 44)]
        first, second = np.triu_indices(len(sample), k=1)
        tangent = sample[second] - sample[first]
        length = np.linalg.norm(tangent, axis=1)
        useful = length >= (.11 if limit > 1 else .14)
        if not np.any(useful):
            break
        tangent = tangent[useful] / length[useful, None]
        normals = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        offsets = np.sum(sample[first[useful]] * normals, axis=1)
        agreement = abs(xy @ normals.T - offsets) <= .018
        best = agreement[:, int(np.argmax(agreement.sum(axis=0)))]
        line = xy[best]
        if len(line) < (.20 if limit > 1 else .55) * len(xy):
            break
        origin = line.mean(0)
        _, _, basis = np.linalg.svd(line - origin, full_matrices=False)
        normal = basis[-1]
        distance = float(origin @ normal)
        if distance < 0:
            normal, distance = -normal, -distance
        inliers = [abs(frame @ normal - distance) <= .024 for frame in frames]
        support = sum(np.count_nonzero(group) >= (6 if limit > 1 else 8) for group in inliers)
        axis = np.array([-normal[1], normal[0]])
        lo, hi = np.percentile(line @ axis, (5, 95))
        if support < 3 or hi - lo < (.115 if limit > 1 else .16):
            break
        lines.append(dict(toward=normal.tolist(), wall_plane_m=distance,
                          span_m=[float(lo), float(hi)], support_frames=int(support)))
        frames = [frame[~group] for frame, group in zip(frames, inliers)]
    if not lines:
        raise ValueError('wall line lacks stable floor contact')
    return lines


def wall_geometry(blobs, projection):
    return wall_lines(blobs, projection)[0]


def project_feet(pixels, projection):
    pixels = np.asarray(pixels, dtype=float)
    if getattr(projection, 'use_raw', False):
        pixels = cv2.fisheye.undistortPoints(pixels[:, None, :], projection.K, projection.D, P=projection.K)[:, 0]
    return projection.floor_contacts(pixels)


def opening_on_wall(feet, panels, projection, width_limits=(.06, .75)):
    """Require the opening and the wall on either side to share a ground line."""
    ground, visible = project_feet(feet, projection)
    if not visible.all():
        return False
    span = ground[1] - ground[0]
    width = np.linalg.norm(span)
    if not width_limits[0] <= width <= width_limits[1]:
        return False
    tangent = span / width
    normal = np.array([-tangent[1], tangent[0]])
    maps = getattr(projection, 'maps', None)
    coverage = None if maps is None else ((maps[0] >= 2) & (maps[0] < 637) & (maps[1] >= 2) & (maps[1] < 477))
    coplanar_sides = 0
    valid_sides = 0
    for panel, foot, direction in zip(panels, feet, (-1., 1.)):
        outward = (panel[:, 0] - foot[0]) * direction
        candidates = panel[(outward >= 6) & (outward <= 80)]
        base = []
        clipped = 0
        for lo in range(6, 80, 5):
            strip = candidates[(candidates[:, 0] - foot[0]) * direction >= lo]
            strip = strip[(strip[:, 0] - foot[0]) * direction < lo + 5]
            if len(strip):
                pt = strip[np.argmax(strip[:, 1])]
                if coverage is not None and not coverage[min(479, int(pt[1]) + 6), int(pt[0])]:
                    clipped += 1
                    continue
                base.append(pt)
        if len(base) < 4:
            if coverage is not None and clipped >= 6:
                valid_sides += 1
                continue
            return False
        points, _ = project_feet(base, projection)
        if len(points) < 4:
            if coverage is not None and clipped >= 6:
                valid_sides += 1
                continue
            return False
        near_points = points[:6]
        direction_ground = (-tangent if direction < 0 else tangent)
        edge = ground[0 if direction < 0 else 1]
        offset = near_points - edge
        lateral = abs(offset @ normal)
        along = offset @ direction_ground
        along_all = (points - edge) @ direction_ground
        slope = float(np.median(lateral / np.maximum(abs(along), .02)))
        if (np.median(lateral) <= .035
                and slope <= .36
                and np.percentile(along_all, 70) >= .025):
            coplanar_sides += 1
            valid_sides += 1
            continue
        # Mildly angled or 90 deg corner jamb on one side while the other side is strictly coplanar.
        if (coverage is not None
                and np.median(lateral) <= .035
                and slope <= .55
                and np.percentile(along_all, 70) >= .025):
            valid_sides += 1
            continue
        perp_all = abs((points - edge) @ normal)
        if (coverage is not None
                and np.percentile(perp_all, 70) >= .035
                and np.median(abs(along) / np.maximum(lateral, .02)) <= .65):
            valid_sides += 1
            continue
        return False
    return coplanar_sides >= (1 if coverage is not None else 2) and valid_sides == 2


def _mask_far_room_columns(mask, projection, *, max_range_m=1.05, cliff_m=0.20):
    """Suppress far-room green walls seen through a doorway opening without breaking near jambs."""
    w = mask.shape[1]
    xs = np.flatnonzero(mask.any(axis=0))
    if not len(xs):
        return mask
    ybot = (mask.shape[0] - 1) - np.argmax(mask[::-1, xs] > 0, axis=0)
    ground, vis = project_feet(np.column_stack((xs, ybot)).astype(float), projection)
    r = np.full(len(xs), np.inf)
    if np.any(vis):
        r[vis] = np.linalg.norm(ground, axis=1)
    out = mask.copy()
    out[:, xs[r > max_range_m]] = 0
    valid_x = xs[r <= max_range_m]
    if len(valid_x) >= 20:
        col_range = np.full(w, np.nan)
        col_range[xs] = r
        rec = np.zeros(w, dtype=bool)
        for x in valid_x:
            rx = col_range[x]
            left_nb = col_range[max(0, x - 16):max(0, x - 2)]
            right_nb = col_range[min(w, x + 3):min(w, x + 17)]
            left_min = np.nanmin(left_nb) if np.isfinite(left_nb).any() else np.inf
            right_min = np.nanmin(right_nb) if np.isfinite(right_nb).any() else np.inf
            if rx - left_min >= cliff_m or rx - right_min >= cliff_m:
                rec[x] = True
        if rec.any():
            out[:, np.flatnonzero(rec)] = 0
    return out


def panel_edges(blob, projection, *, strict_green=False):
    rgb = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    if rgb is None or rgb.shape != (480, 640, 3):
        raise ValueError('expected a 640x480 camera image')
    near = getattr(projection, 'use_raw', False)
    if not near:
        rgb = projection.rectify(rgb)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
    shadow = cv2.inRange(hsv, (86, 85, 3), (122 if near else 115, 255, 55))
    limits = (((55, 103, 4), (102 if near else 90, 255, 170)),
              ((32, 45, 15), (102 if near else 95, 255, 255)))
    if strict_green:
        seed, attached_shadow = directed_wall_masks(hsv, near)
        picks = green_panel_openings(seed, attached_shadow, projection, near, width_limits=(.05, 2.))
        if not picks and not near:
            picks = green_panel_openings(
                seed, attached_shadow, projection, near, width_limits=(.05, 2.), suppress_far_room=True,
            )
        return rgb, picks
    for suppress_far in (False, True):
        if suppress_far and near:
            continue
        for lower, upper in limits:
            seed = cv2.inRange(hsv, lower, upper)
            picks = green_panel_openings(
                seed, shadow, projection, near, width_limits=(.06, .75), suppress_far_room=suppress_far,
            )
            if picks:
                return rgb, picks
    return rgb, []


def green_panel_openings(seed, shadow, projection, near, width_limits, *, suppress_far_room=False):
    mask = cv2.bitwise_or(seed, shadow)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    if suppress_far_room:
        mask = _mask_far_room_columns(mask, projection)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    panels = []
    for contour in contours:
        if cv2.contourArea(contour) < (650 if near else 4500):
            continue
        region = np.zeros_like(mask)
        cv2.drawContours(region, [contour], -1, 255, cv2.FILLED)
        if np.count_nonzero(seed & region) >= .045 * np.count_nonzero(region):
            panels.append(contour)
    panels.sort(key=lambda c: cv2.boundingRect(c)[0])
    picks = []
    for left, right in zip(panels, panels[1:]):
        left_box, right_box = cv2.boundingRect(left), cv2.boundingRect(right)
        inner_edges = []
        for panel, box, inside_edge in (
            (left, left_box, left_box[0] + left_box[2] - 1), (right, right_box, right_box[0]),
        ):
            dense = panel[:, 0]
            jamb_strip = dense[abs(dense[:, 0] - inside_edge) <= 9]
            foot_y = int(jamb_strip[:, 1].max())
            foot = jamb_strip[jamb_strip[:, 1] >= foot_y - 2]
            # The wall must continue above its near edge. A fixed straight
            # segment test fails on the bent/wide-angle outline of the panel.
            foot_x = int(np.median(foot[:, 0]))
            x0, x1 = max(0, foot_x-70), min(mask.shape[1], foot_x+70)
            y0, y1 = max(0, foot_y-110), max(0, foot_y-25)
            band = mask[y0:y1,x0:x1]
            supported_rows = np.count_nonzero(np.count_nonzero(band,axis=1) >= 12)
            inner_edges.append(np.median(foot, axis=0) if supported_rows >= (27 if near else 60) else None)
        if any(edge is None for edge in inner_edges):
            continue
        l, r = np.array(inner_edges, dtype=int)
        gap = r[0] - l[0]
        if gap < 40 or l[0] < 12 or r[0] > 627:
            continue
        if opening_on_wall((l, r), (left[:, 0], right[:, 0]), projection, width_limits):
            picks.append([l.tolist(), r.tolist()])
    return picks


def geometry(blobs, projection):
    picks = [panel_edges(blob, projection)[1] for blob in blobs]
    samples = np.array([found[0] for found in picks if len(found) == 1])
    minimum = max(3, (3 * len(blobs) + 4) // 5)
    if len(samples) < minimum:
        raise ValueError('three or more agreeing door views needed')
    distance = np.linalg.norm(samples[:, None] - samples[None, :], axis=3).max(axis=2)
    groups = distance <= 8
    group = groups[int(np.argmax(groups.sum(axis=1)))]
    if np.count_nonzero(group) < minimum:
        raise ValueError('door edges moved between settled frames')
    return door_from_pixels(np.median(samples[group], axis=0), projection)


def door_candidates(blobs, projection):
    """Return each consistent green opening, including views with multiple gaps."""
    picks = [np.asarray(panel_edges(blob, projection, strict_green=True)[1], dtype=float).reshape(-1, 2, 2)
             for blob in blobs]
    if not picks:
        return []
    minimum = max(3, (3 * len(blobs) + 4) // 5)
    doors = []
    for candidate in np.concatenate(picks):
        matches = []
        for frame in picks:
            if len(frame):
                errors = np.linalg.norm(frame - candidate, axis=2).max(axis=1)
                index = int(np.argmin(errors))
                if errors[index] <= 8:
                    matches.append(frame[index])
        if len(matches) < minimum:
            continue
        pixels = np.median(matches, axis=0)
        if any(np.linalg.norm(pixels - door['pixels'], axis=1).max() <= 8 for door in doors):
            continue
        try:
            doors.append(dict(door_from_pixels(pixels, projection, (.05, 2.)), support_frames=len(matches)))
        except ValueError:
            continue
    return doors


def door_from_pixels(pixels, projection, width_limits=(.06, .75)):
    points, visible = project_feet(pixels, projection)
    if not visible.all():
        raise ValueError('door jamb feet are too near the horizon')
    center = points.mean(0)
    norm = float(np.linalg.norm(points[1] - points[0]))
    if not width_limits[0] <= norm <= width_limits[1]:
        raise ValueError('door span inconsistent with the observed panels')
    tangent = (points[1] - points[0]) / norm
    toward = np.array([-tangent[1], tangent[0]])
    if toward @ center < 0:
        toward = -toward
    return dict(pixels=pixels.tolist(), jambs=points.tolist(), center=center.tolist(), toward=toward.tolist(),
                wall_plane_m=float(toward @ center), width_m=norm)

