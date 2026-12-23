"""Live visual-servoing doorway-segment tracker and perpendicular aligner.

Inspired by face_align.py / approach_core.py:
1. Survey monotonically in the requested direction until a gap between two green
   walls (a line segment connecting the left/right jamb floor contacts) is seen.
2. Turn the chassis to bring that doorway line segment into the front camera
   view (pan=1500, wrist=740).
3. Track the doorway line segment directly in live camera frames (no fragile
   long-range odometry):
   - Keep the gap midpoint centered in the camera (turn).
   - Orbit sideways (strafe) until the chassis forward axis is perpendicular to
     the doorway line segment (|yaw_err| <= yaw_tol).
   - Fine-center and adjust distance to the doorway threshold standoff.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import signal
import socket
import sys
import time

import cv2
import numpy as np

from green_wall_mapper import camera_geometry
from ras1_door_observation import CameraProjection, door_candidates, wall_lines
from run_ras1_door_approach import (
    AXES,
    RAS2_AXES,
    UGRP1_AXES,
    UGRP1_WRIST,
    interrupted,
    load_ras2_optics,
)

PAN_CENTER = 1500
PAN_DEG_PER_PWM = 180. / 2000.
SEARCH_WRIST = 740

SURVEY_PANS = {
    'front': (1500, 1300, 1700, 1100, 1900, 900, 2100),
    'right': (1500, 1250, 1000, 750, 600),
    'left': (1500, 1750, 2000, 2250, 2400),
    'back': (1500, 1000, 2000, 600, 2400),
}
SCAN_LEAD_PAN = {'right': 950, 'left': 2050, 'front': 1500, 'back': 950}


def rig_action(axes, mode, sign):
    """Map logical (fwd/lat/turn, +1/-1) to the rig's physical wheel command."""
    if mode == 'turn':
        return 'rotate-left' if sign > 0 else 'rotate-right'
    target = np.array([1., 0.]) if mode == 'fwd' else np.array([0., 1.])
    if sign < 0:
        target = -target
    best = max(axes.items(), key=lambda item: float(np.dot(item[1][:2], target)))
    if float(np.dot(best[1][:2], target)) < .5:
        raise ValueError(f'no axis matches {mode} sign={sign}')
    return best[0]


def segment_metrics(door):
    """Extract live visual-servoing errors from a detected doorway segment."""
    jambs = np.asarray(door['jambs'], dtype=float)
    pixels = np.asarray(door['pixels'], dtype=float)
    center = np.asarray(door['center'], dtype=float)
    normal = np.asarray(door['toward'], dtype=float)
    tangent = np.array([-normal[1], normal[0]])
    yaw_err_deg = math.degrees(math.atan2(normal[1], normal[0]))
    bearing_deg = math.degrees(math.atan2(center[1], center[0]))
    cx_px = float(pixels[:, 0].mean() - 320.0)
    distance_m = float(center @ normal)
    lateral_m = float(center @ tangent)
    return dict(
        jambs=jambs.tolist(),
        pixels=pixels.tolist(),
        center=center.tolist(),
        toward=normal.tolist(),
        width_m=float(door['width_m']),
        yaw_err_deg=yaw_err_deg,
        bearing_deg=bearing_deg,
        cx_px=cx_px,
        distance_m=distance_m,
        lateral_m=lateral_m,
        support_frames=int(door.get('support_frames', 0)),
    )


def pick_best_segment(doors):
    """Prefer the most strongly supported, widest valid doorway segment."""
    if not doors:
        return None
    best = max(doors, key=lambda d: (int(d.get('support_frames', 0)), float(d['width_m'])))
    return segment_metrics(best)


def estimate_fwd_step_m(observations, commands, default_step_m=.0315):
    """Estimate straight forward stride per 0.10s pulse from this run's own observations."""
    obs_by_label = {o['label']: o for o in observations}
    samples = []
    for cmd in commands:
        if cmd.get('reason') != 'adjust_standoff_distance' or cmd.get('mode') != 'fwd' or cmd.get('sign', 0) <= 0:
            continue
        lbl = cmd.get('obs_label')
        next_lbl = cmd.get('next_obs_label')
        if lbl in obs_by_label and next_lbl in obs_by_label:
            delta = obs_by_label[lbl]['distance_m'] - obs_by_label[next_lbl]['distance_m']
            dur = float(cmd.get('duration_s', .10))
            if dur > 0:
                per_100ms = delta * (.10 / dur)
                if .015 <= per_100ms <= .055:
                    samples.append(per_100ms)
    step_m = float(np.median(samples)) if len(samples) >= 2 else float(default_step_m)
    return float(np.clip(step_m, .024, .042)), len(samples)


def plan_doorway_placement(
    seg,
    *,
    step_m,
    solve_ik,
    forward_kinematics,
    gripper_link_cm=10.0,
    base_floor_cm=3.25,
    pulse_per_deg=100.0 / 9.0,
    pan_center=PAN_CENTER,
    r_nom_cm=14.8,
    drop_height_floor_cm=1.70,
):
    """Plan straight advance pulses + calibrated arm IK waypoints to place a 3cm cube on the doorway segment."""
    dist_cm = float(seg['distance_m']) * 100.0
    lat_cm = float(seg['lateral_m']) * 100.0
    step_cm = float(step_m) * 100.0
    n_fwd = max(0, int(round((dist_cm - r_nom_cm) / step_cm)))
    x_rem_cm = dist_cm - n_fwd * step_cm
    if x_rem_cm < 13.2 and n_fwd > 0:
        n_fwd -= 1
        x_rem_cm += step_cm
    elif x_rem_cm > 16.4:
        n_fwd += 1
        x_rem_cm -= step_cm
    if x_rem_cm < 12.0:
        raise ValueError(f'unsafe placement standoff x_rem={x_rem_cm:.2f}cm (<12.0cm)')
    pan_deg = math.degrees(math.atan2(lat_cm, max(1.0, x_rem_cm)))
    base_pan = max(1350, min(1650, int(round(pan_center + pan_deg * pulse_per_deg))))
    r_place_cm = float(np.clip(math.hypot(x_rem_cm, lat_cm), 13.2, 16.5))
    drop_z_axle = float(drop_height_floor_cm) - float(base_floor_cm)

    def _ik_with_fallback(r_cm, z_axle, pitch):
        for dz in (0.0, 0.25, 0.50):
            try:
                return solve_ik(r_cm, z_axle + dz, pitch)
            except RuntimeError:
                continue
        raise RuntimeError(f'no safe placement IK for r={r_cm:.2f}cm z_axle={z_axle:.2f}cm')

    hover_pose = {**_ik_with_fallback(r_place_cm, 4.75, -55.0), 6: base_pan}
    mid_pose = {**_ik_with_fallback(r_place_cm, 1.25, -62.0), 6: base_pan}
    drop_pose = {**_ik_with_fallback(r_place_cm, drop_z_axle, -65.0), 6: base_pan}
    fk_drop = forward_kinematics(drop_pose, gripper_link_cm)
    return dict(
        n_fwd=n_fwd,
        step_m=round(float(step_m), 5),
        initial_dist_cm=round(dist_cm, 2),
        x_rem_cm=round(x_rem_cm, 2),
        lat_cm=round(lat_cm, 2),
        r_place_cm=round(r_place_cm, 2),
        pan_deg=round(pan_deg, 2),
        base_pan=base_pan,
        hover_pose=hover_pose,
        mid_pose=mid_pose,
        drop_pose=drop_pose,
        fk_drop=dict(
            radius_cm=round(float(fk_drop.radius_cm), 2),
            height_floor_cm=round(float(fk_drop.height_cm + base_floor_cm), 2),
            pitch_deg=round(float(fk_drop.pitch_deg), 1),
        ),
    )


class DoorSegmentAligner:
    """Direct RGB doorway-segment aligner with inward chord orbit & anti-bounce FOV lock."""

    def __init__(self, *, stop_distance_m=.40, yaw_tol_deg=5.0, lat_tol_m=.032, dist_tol_m=.035):
        self.stop_distance_m = stop_distance_m
        self.yaw_tol_deg = yaw_tol_deg
        self.lat_tol_m = lat_tol_m
        self.dist_tol_m = dist_tol_m
        self.duration = {'turn': .075, 'lat': .12, 'fwd': .095}
        self.last = None
        self.last_seg = None
        self.last_fwd_sign = 0
        self.fwd_flips = 0
        self.settled_ok = 0
        self.lost_streak = 0
        self.fwd_recoveries = 0
        self.retreat_count = 0
        self.fov_min_dist = None

    def _target_dist(self, seg):
        base = max(self.stop_distance_m, .72 * seg['width_m'])
        if self.fov_min_dist is not None:
            base = max(base, self.fov_min_dist - .005)
        return base

    def _adapt_duration(self, seg):
        if self.last is None:
            return
        mode, before = self.last
        target_d = self._target_dist(seg)
        current = {'turn': seg['cx_px'], 'lat': seg['yaw_err_deg'], 'fwd': seg['distance_m']}[mode]
        dead = {'turn': 4.0, 'lat': 0.8, 'fwd': 0.004}[mode]
        max_dur = {'turn': .12, 'lat': .155, 'fwd': .14}[mode]
        if abs(current - before) < dead:
            self.duration[mode] = min(max_dur, self.duration[mode] + .02)
        elif mode in ('turn', 'lat') and before * current < 0:
            self.duration[mode] = max(.045, self.duration[mode] - .02)
        elif mode == 'fwd' and (before - target_d) * (current - target_d) < 0:
            self.duration[mode] = max(.045, self.duration[mode] - .02)
        self.last = None

    def decide(self, seg):
        """Return (mode, sign, duration, reason) or None when aligned."""
        if seg is None:
            self.settled_ok = 0
            self.lost_streak += 1
            prev_mode = self.last[0] if self.last is not None else None
            self.last = None
            if self.lost_streak > 6 or self.last_seg is None:
                raise ValueError('lost doorway segment during visual alignment')
            prev = self.last_seg
            if prev_mode == 'fwd' and self.last_fwd_sign > 0:
                # Advancing pushed a jamb out of FOV -> latch minimum visible distance and step back once.
                self.fov_min_dist = max(self.fov_min_dist or 0., prev['distance_m'])
                self.fwd_recoveries += 1
                self.last_fwd_sign = -1
                return 'fwd', -1, .095, 'recover_retreat'
            if prev_mode == 'fwd' or math.hypot(*prev['center']) < self._target_dist(prev) - .07:
                self.fwd_recoveries += 1
                self.last_fwd_sign = -1
                return 'fwd', -1, .095, 'recover_retreat'
            turn_sign = -1 if prev['cx_px'] >= 0 else 1
            return 'turn', turn_sign, .075, 'recover_turn'

        self.lost_streak = 0
        self._adapt_duration(seg)
        self.last_seg = seg

        cx = seg['cx_px']
        yaw = seg['yaw_err_deg']
        dist = seg['distance_m']
        range_m = math.hypot(*seg['center'])
        lat = seg['lateral_m']
        target_dist = self._target_dist(seg)

        # 1. Keep the doorway gap tightly centered so orbiting never swings a jamb out of view.
        if abs(cx) > 22.0 or abs(seg['bearing_deg']) > 6.5:
            sign = -1 if cx > 0 else 1
            dur = min(.11, max(self.duration['turn'], abs(seg['bearing_deg']) / 120.))
            self.last = ('turn', cx)
            self.settled_ok = 0
            return 'turn', sign, dur, 'center_gap_in_view'

        # 2. If truly too close (straight-line range, not oblique plane distance), step back sparingly.
        if range_m < target_dist - .06 and abs(yaw) > self.yaw_tol_deg + 1.5 and self.retreat_count < 3:
            self.last = ('fwd', dist)
            self.last_fwd_sign = -1
            self.retreat_count += 1
            self.settled_ok = 0
            return 'fwd', -1, self.duration['fwd'], 'retreat_for_orbit_clearance'

        # 3. Inward chord-assisted orbit: counteract outward spiral so we stay inside the room center.
        if abs(yaw) > self.yaw_tol_deg:
            if dist > target_dist + .025 and (self.fov_min_dist is None or dist > self.fov_min_dist + .02):
                self.last = ('fwd', dist)
                self.last_fwd_sign = 1
                self.settled_ok = 0
                return 'fwd', 1, .085, 'orbit_chord_inward'
            # yaw > 0 means doorway normal points left of robot -> strafe right (-1), then step 1 turns left.
            sign = -1 if yaw > 0 else 1
            self.last = ('lat', yaw)
            self.settled_ok = 0
            return 'lat', sign, self.duration['lat'], 'orbit_perpendicular_to_segment'

        # 4. Fine-center laterally on the doorway midpoint.
        if abs(lat) > self.lat_tol_m:
            sign = 1 if lat > 0 else -1
            self.last = None
            self.settled_ok = 0
            return 'lat', sign, min(.13, self.duration['lat']), 'fine_center_lateral'
        if abs(seg['bearing_deg']) > 6.5:
            sign = 1 if seg['bearing_deg'] > 0 else -1
            self.last = ('turn', cx)
            self.settled_ok = 0
            return 'turn', sign, .055, 'fine_center_turn'

        # 5. Adjust range straight along the doorway normal without ever oscillating at the FOV edge.
        if abs(dist - target_dist) > self.dist_tol_m and self.fwd_flips < 2:
            sign = 1 if dist > target_dist else -1
            if sign > 0 and self.fov_min_dist is not None and dist <= self.fov_min_dist + .015:
                pass
            else:
                if self.last_fwd_sign and self.last_fwd_sign == -sign:
                    self.fwd_flips += 1
                if self.fwd_flips < 2:
                    self.last = ('fwd', dist)
                    self.last_fwd_sign = sign
                    self.settled_ok = 0
                    return 'fwd', sign, self.duration['fwd'], 'adjust_standoff_distance'

        self.settled_ok += 1
        if self.settled_ok >= 2:
            return None
        return 'hold', 0, 0., 'confirm_alignment'


class _V4L2Camera:
    """Direct V4L2 camera wrapper returning fresh JPEG frames (used on ras1 when ustreamer is off)."""

    def __init__(self, index=0):
        self._cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not self._cap.isOpened():
            self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            raise RuntimeError(f'could not open V4L2 camera {index}')
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def read(self):
        for _ in range(2):
            ok, frame = self._cap.read()
        if not ok or frame is None:
            raise RuntimeError('V4L2 camera read failed')
        ok, enc = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            raise RuntimeError('JPEG encode failed')
        return enc.tobytes(), time.monotonic()

    def close(self):
        self._cap.release()


def run(args):
    rig = args.rig
    if socket.gethostname() != rig:
        raise ValueError(f'expected {rig} to match the device hostname')

    sys.path.insert(0, str(args.runtime))
    import masterpi_control as control
    CameraSource = None
    if rig != 'ras1':
        from camera_source import CameraSource

    if rig == 'ras2':
        if args.ras2_optics is None:
            raise ValueError('ras2 requires --ras2-optics')
        sys.path.insert(0, str(args.ras2_optics))
        profile, mounting = load_ras2_optics(args.ras2_optics)
        import geometry as arm_geom
        from poses import GRIPPER_ID, GRIPPER_OPEN, POSE_SEARCH, servo_steps
        axes = RAS2_AXES
        rectified_scale = .65
    elif rig == 'ugrp1':
        if args.lens is None:
            raise ValueError('ugrp1 requires --lens')
        profile = json.loads(args.lens.read_text())
        mounting = camera_geometry
        axes = UGRP1_AXES
        rectified_scale = .9
        if args.prepare_camera:
            pickup = Path.home() / 'MasterPi/tools/red_block'
            sys.path.insert(0, str(pickup))
            from poses import POSE_SEARCH, servo_steps
    else:
        if args.lens is None:
            raise ValueError('ras1 requires --lens')
        profile = json.loads(args.lens.read_text())
        mounting = camera_geometry
        axes = AXES
        rectified_scale = .8

    stop_distance_cm = args.stop_distance_cm
    if stop_distance_cm is None:
        stop_distance_cm = 29.0 if rig == 'ras1' else 40.0
    front_clear_m = .10 if rig == 'ras1' else .16
    side_clear_m = .13 if rig == 'ras1' else .20

    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=False)
    result = dict(
        robot=rig,
        mode='track_door_segment',
        direction=args.direction,
        stop_distance_m=stop_distance_cm / 100.,
        status='hold',
        stopped=False,
        commands=[],
        observations=[],
    )
    started = time.monotonic()
    cap = None
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGALRM):
        signal.signal(sig, interrupted)
    signal.alarm(420)

    def set_camera(servo, *, pan=None, wrist=None):
        for joint, pwm in ((3, wrist), (6, pan)):
            if pwm is not None and control.load_pose_state().get(joint) != pwm:
                servo.write_servo(joint, pwm, .50)
                time.sleep(.75)

    scan_idx = 0

    def capture_and_detect(label, pan, frames=8):
        nonlocal scan_idx
        set_camera(servo, pan=pan, wrist=SEARCH_WRIST)
        pose = control.load_pose_state()
        proj = CameraProjection(profile, pose, mounting, rectified_scale=rectified_scale)
        blobs, files = [], []
        # Flush 2 startup frames, then collect up to 4 fresh unique JPEGs.
        for idx in range(frames + 4):
            data, _ = cap.read()
            time.sleep(.115)
            if idx < 2:
                continue
            digest = hashlib.sha256(data).hexdigest()
            if any(digest == old['sha256'] for old in files):
                continue
            fname = f'seg-{scan_idx:03d}-{label}-pan-{pan}-{len(blobs)}.jpg'
            (out_dir / fname).write_bytes(data)
            blobs.append(data)
            files.append(dict(file=fname, sha256=digest))
            if len(blobs) >= 4:
                break
        scan_idx += 1
        if len(blobs) < 3:
            raise RuntimeError('could not read three fresh camera frames')
        doors = door_candidates(blobs, proj)
        seg = pick_best_segment(doors)
        try:
            walls = wall_lines(blobs, proj, limit=4)
        except ValueError:
            walls = []
        front_walls = [w['wall_plane_m'] for w in walls if w['toward'][0] > .55]
        left_walls = [w['wall_plane_m'] for w in walls if w['toward'][1] > .55]
        right_walls = [w['wall_plane_m'] for w in walls if w['toward'][1] < -.55]
        walls_info = dict(
            front=min(front_walls) if front_walls else None,
            left=min(left_walls) if left_walls else None,
            right=min(right_walls) if right_walls else None,
        )
        if seg is not None:
            entry = dict(label=label, pan=pan, t=round(time.monotonic() - started, 2), **seg)
            result['observations'].append(entry)
            print(
                f'{label} (pan={pan}): cx={seg["cx_px"]:+.1f}px yaw={seg["yaw_err_deg"]:+.1f}deg '
                f'dist={seg["distance_m"]:.3f}m lat={seg["lateral_m"]:+.3f}m w={seg["width_m"]:.3f}m',
                flush=True,
            )
        return seg, walls_info

    def pulse(motors, mode, sign, duration, reason, *, obs_label=None):
        action = rig_action(axes, mode, sign)
        if mode == 'turn':
            speed = 35
        elif rig == 'ras2':
            speed = 40
        elif rig == 'ras1':
            speed = 45 if mode == 'fwd' else 38
        else:
            speed = axes[action][2]
        duration = float(np.clip(duration, .045, .22))
        cmd = dict(mode=mode, sign=int(sign), action=action, speed=speed,
                   duration_s=round(duration, 4), reason=reason, t=round(time.monotonic() - started, 2))
        if obs_label is not None:
            cmd['obs_label'] = obs_label
        result['commands'].append(cmd)
        print(f'  -> {reason}: {mode}({sign:+d}) => {action} spd={speed} dur={duration:.3f}s', flush=True)
        control._run_motion(motors, control.drive_speeds(action, speed), duration)
        time.sleep(.22)
        return cmd

    def move_arm_pose(servo, target, *, lowering):
        cur = control.load_pose_state()
        for joint, pwm, dur in servo_steps(cur or None, target, lowering=lowering):
            servo.write_servo(joint, pwm, dur)
            time.sleep(dur + .14)

    try:
        with control.acquire_actuator_lease(owner='track-door-segment'):
            motors = control.MotorTransport()
            servo = control.ServoTransport()
            try:
                control.stop_all(motors, context='track-door-start')
                if rig == 'ras1':
                    cap = _V4L2Camera(0)
                else:
                    try:
                        cap = CameraSource()
                        cap.read()
                    except Exception:
                        cap = _V4L2Camera(0)
                pose = control.load_pose_state()
                if rig == 'ras2' and args.prepare_camera:
                    if args.after_pick:
                        # Safe sequential lift/reposition without touching gripper servo 1 (holds picked cube).
                        for joint, pwm in ((5, 1320), (4, 2320), (3, SEARCH_WRIST), (6, PAN_CENTER)):
                            servo.write_servo(joint, pwm, .65)
                            time.sleep(.75)
                    else:
                        target = {3: SEARCH_WRIST, 4: 2320, 5: 1320, 6: PAN_CENTER}
                        for joint, pwm, dur in servo_steps(pose or None, target, lowering=True):
                            servo.write_servo(joint, pwm, dur)
                            time.sleep(dur + .12)
                elif rig == 'ugrp1' and args.prepare_camera:
                    if pose.get(4) != 2320 or pose.get(5) != 1320:
                        target = dict(POSE_SEARCH)
                        target[6] = PAN_CENTER
                        for joint, pwm, dur in servo_steps(pose or None, target, lowering=True):
                            servo.write_servo(joint, pwm, dur)
                            time.sleep(dur + .12)
                    set_camera(servo, wrist=SEARCH_WRIST, pan=PAN_CENTER)
                elif rig == 'ras1' and args.prepare_camera:
                    for joint, pwm in ((5, 1320), (4, 2320), (3, SEARCH_WRIST), (6, PAN_CENTER)):
                        servo.write_servo(joint, pwm, .55)
                        time.sleep(.65)
                else:
                    set_camera(servo, wrist=SEARCH_WRIST, pan=PAN_CENTER)

                if args.move:
                    readings = []
                    for _ in range(10):
                        try:
                            v = control.probe_hardware()['battery_mv']
                        except control.ControlError:
                            continue
                        if any(abs(v - old) <= 500 for old in readings):
                            result['battery_mv'] = v
                            break
                        readings.append(v)
                    if 'battery_mv' not in result:
                        raise ValueError('controller battery check did not stabilize')

                if args.unwind is not None:
                    prior = json.loads(args.unwind.read_text())
                    for item in reversed(prior.get('commands', [])):
                        pulse(motors, item['mode'], -int(item['sign']), float(item['duration_s']), 'unwind_return')
                    set_camera(servo, pan=PAN_CENTER, wrist=SEARCH_WRIST)
                    result['status'] = 'unwound'
                    return 0

                # Phase 0 (optional): Blind pre-turn to compensate for rotation during prior block pickup.
                # Keeps camera centered and ignores opposite doorways until facing the original target hemisphere.
                if args.move and abs(args.pre_turn_deg) >= 8.0:
                    deg_per_pulse = 8.0 if rig == 'ras2' else (4.2 if rig == 'ras1' else 6.0)
                    turn_sign = 1 if args.pre_turn_deg > 0 else -1
                    n_pulses = max(1, min(48, int(round(abs(args.pre_turn_deg) / deg_per_pulse))))
                    result['pre_turn'] = dict(
                        requested_deg=round(float(args.pre_turn_deg), 2),
                        turn_sign=turn_sign,
                        pulses=n_pulses,
                        deg_per_pulse=deg_per_pulse,
                    )
                    print(
                        f'PRE-TURN: rotating {args.pre_turn_deg:+.1f}deg ({n_pulses} pulses, sign={turn_sign:+d}) '
                        f'to face original target doorway hemisphere',
                        flush=True,
                    )
                    set_camera(servo, pan=PAN_CENTER, wrist=SEARCH_WRIST)
                    pre_clears = 0
                    for idx in range(n_pulses):
                        if idx > 0 and idx % 5 == 0:
                            _, winfo = capture_and_detect(f'preturn-{idx:02d}', PAN_CENTER)
                            if winfo['front'] is not None and winfo['front'] < front_clear_m and pre_clears < 2:
                                pulse(motors, 'fwd', -1, .10, 'pre_turn_clear_front_wall')
                                pre_clears += 1
                        pulse(motors, 'turn', turn_sign, .095, 'pre_turn_to_target_heading')

                # Phase 1: Survey monotonically in requested direction until a green-wall gap segment appears.
                found_seg, found_pan = None, PAN_CENTER
                for pan in SURVEY_PANS[args.direction]:
                    seg, _ = capture_and_detect('survey', pan)
                    if seg is not None:
                        found_seg, found_pan = seg, pan
                        break

                if not args.move:
                    if found_seg is not None:
                        result['selected_segment'] = found_seg
                    result['status'] = 'observed'
                    return 0

                if found_seg is None:
                    turn_sign = 1 if args.direction == 'left' else -1
                    lead_pan = SCAN_LEAD_PAN[args.direction]
                    scan_clears = 0
                    for step in range(65):
                        seg, winfo = capture_and_detect(f'scan-{step:02d}', lead_pan)
                        if seg is not None:
                            found_seg, found_pan = seg, lead_pan
                            break
                        if winfo['front'] is not None and winfo['front'] < front_clear_m and scan_clears < 2:
                            pulse(motors, 'fwd', -1, .10, 'scan_clear_front_wall')
                            scan_clears += 1
                            continue
                        scan_clears = 0
                        pulse(motors, 'turn', turn_sign, .095, 'scan_turn')
                if found_seg is None:
                    raise ValueError('no doorway gap found in the requested direction')

                # Phase 2: Bring the detected doorway segment straight ahead (pan=1500) in staged pan steps
                # so close-range wide doorways are never skipped between turn pulses.
                if found_pan != PAN_CENTER:
                    pan_diff = PAN_CENTER - found_pan
                    n_stages = max(1, int(math.ceil(abs(pan_diff) / 275.0)))
                    stage_pans = [
                        int(round(found_pan + pan_diff * (i + 1) / n_stages))
                        for i in range(n_stages)
                    ]
                    stage_pans[-1] = PAN_CENTER
                    turn_sign = 1 if found_seg['bearing_deg'] > 0 else -1
                    seg = None
                    for s_idx, target_pan in enumerate(stage_pans):
                        set_camera(servo, pan=target_pan, wrist=SEARCH_WRIST)
                        seg = None
                        bring_clears = 0
                        for step in range(16):
                            seg, winfo = capture_and_detect(f'bring-s{s_idx}-{step:02d}', target_pan)
                            if seg is not None:
                                turn_sign = 1 if seg['bearing_deg'] > 0 else -1
                                break
                            if winfo['front'] is not None and winfo['front'] < front_clear_m and bring_clears < 2:
                                pulse(motors, 'fwd', -1, .10, 'bring_clear_front_wall')
                                bring_clears += 1
                                continue
                            bring_clears = 0
                            pulse(motors, 'turn', turn_sign, .062, 'bring_gap_to_front')
                        if seg is None:
                            raise ValueError(f'could not bring detected doorway to pan={target_pan}')
                else:
                    seg = found_seg

                # Phase 3: Direct live visual-servoing orbit & perpendicular alignment (pan=1500).
                aligner = DoorSegmentAligner(
                    stop_distance_m=stop_distance_cm / 100.,
                    yaw_tol_deg=args.yaw_tol_deg,
                    lat_tol_m=.024 if rig == 'ras1' else .032,
                    dist_tol_m=.028 if rig == 'ras1' else .035,
                )
                last_cmd = None
                cur_label = result['observations'][-1]['label'] if result['observations'] else None
                for step in range(80):
                    if step > 0:
                        cur_label = f'align-{step:02d}'
                        seg, winfo = capture_and_detect(cur_label, PAN_CENTER)
                        if last_cmd is not None and seg is not None:
                            last_cmd['next_obs_label'] = cur_label
                    else:
                        winfo = dict(front=None, left=None, right=None)
                    decision = aligner.decide(seg)
                    if decision is None:
                        result['final_segment'] = seg
                        result['status'] = 'aligned_to_door_segment'
                        break
                    mode, sign, dur, reason = decision
                    if mode == 'hold':
                        last_cmd = None
                        continue
                    if mode == 'fwd' and sign > 0 and winfo['front'] is not None and winfo['front'] < front_clear_m:
                        raise ValueError('front wall too close to advance further')
                    if mode == 'lat':
                        side_wall = winfo['left'] if sign > 0 else winfo['right']
                        if side_wall is not None and side_wall < side_clear_m:
                            # Side wall is close in strafe direction -> step inward toward open doorway instead.
                            if winfo['front'] is None or winfo['front'] > front_clear_m + .04:
                                mode, sign, dur, reason = 'fwd', 1, .085, 'avoid_side_wall_inward'
                    last_cmd = pulse(motors, mode, sign, dur, reason, obs_label=cur_label)
                else:
                    result['final_segment'] = aligner.last_seg
                    raise ValueError('alignment step budget reached')

                # Phase 4 (optional): Advance to doorway line segment, place 3cm cube via calibrated IK, retreat & verify.
                if args.place_on_door_line:
                    if rig != 'ras2':
                        raise ValueError('--place-on-door-line is currently calibrated for ras2')
                    step_m, n_cal = estimate_fwd_step_m(
                        result['observations'],
                        result['commands'],
                        default_step_m=args.fwd_step_cm / 100.,
                    )
                    plan = plan_doorway_placement(
                        result['final_segment'],
                        step_m=step_m,
                        solve_ik=arm_geom.solve_ik,
                        forward_kinematics=arm_geom.forward_kinematics,
                        gripper_link_cm=arm_geom.GRIPPER_LINK,
                        base_floor_cm=arm_geom.ROBOT_BASE_FLOOR_HEIGHT_CM,
                        pulse_per_deg=arm_geom.PULSE_PER_DEGREE,
                        pan_center=arm_geom.BASE_CENTER,
                        drop_height_floor_cm=args.drop_height_floor_cm,
                    )
                    plan['step_m_samples'] = n_cal
                    result['place_plan'] = plan
                    print(
                        f'PLACE PLAN: dist={plan["initial_dist_cm"]:.2f}cm lat={plan["lat_cm"]:+.2f}cm '
                        f'n_fwd={plan["n_fwd"]} (step={plan["step_m"]*100:.2f}cm, n={n_cal}) -> '
                        f'r={plan["r_place_cm"]:.2f}cm pan={plan["base_pan"]} '
                        f'drop_fk=(r={plan["fk_drop"]["radius_cm"]}cm, hf={plan["fk_drop"]["height_floor_cm"]}cm)',
                        flush=True,
                    )
                    for idx in range(plan['n_fwd']):
                        pulse(motors, 'fwd', 1, .10, f'place_advance_{idx + 1}')
                    time.sleep(.25)
                    move_arm_pose(servo, plan['hover_pose'], lowering=True)
                    move_arm_pose(servo, plan['mid_pose'], lowering=True)
                    move_arm_pose(servo, plan['drop_pose'], lowering=True)
                    time.sleep(.40)
                    print('  -> release cube: gripper open', flush=True)
                    servo.write_servo(GRIPPER_ID, GRIPPER_OPEN, .65)
                    time.sleep(.85)
                    move_arm_pose(servo, plan['mid_pose'], lowering=False)
                    move_arm_pose(servo, plan['hover_pose'], lowering=False)
                    move_arm_pose(servo, {**POSE_SEARCH, 6: PAN_CENTER}, lowering=False)
                    time.sleep(.20)
                    for idx in range(plan['n_fwd']):
                        pulse(motors, 'fwd', -1, .10, f'place_retreat_{idx + 1}')
                    time.sleep(.30)
                    post_seg, _ = capture_and_detect('post-place-verify', PAN_CENTER)
                    result['post_place_segment'] = post_seg
                    result['status'] = 'placed_on_door_line'
            finally:
                control.stop_all(motors, context='track-door-final')
                result['stopped'] = True
    except Exception as error:
        result['reason'] = str(error)
    finally:
        if cap:
            cap.close()
        signal.alarm(0)
        (out_dir / 'result.json').write_text(json.dumps(result, indent=2) + '\n')

    summary = {k: v for k, v in result.items() if k not in ('commands', 'observations')}
    summary['command_count'] = len(result['commands'])
    print(json.dumps(summary), flush=True)
    return 0 if result['status'] in ('aligned_to_door_segment', 'placed_on_door_line', 'observed', 'unwound') else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--rig', choices=('ras1', 'ras2', 'ugrp1'), required=True)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--lens', type=Path)
    parser.add_argument('--ras2-optics', type=Path)
    parser.add_argument('--direction', choices=('front', 'back', 'left', 'right'), required=True)
    parser.add_argument('--stop-distance-cm', type=float, default=None,
                        help='target standoff distance in lens-frame cm (default: 29.0 for ras1, 40.0 for ras2/ugrp1)')
    parser.add_argument('--yaw-tol-deg', type=float, default=5.0)
    parser.add_argument('--unwind', type=Path, help='reverse commands from a prior result.json to return near start')
    parser.add_argument('--place-on-door-line', action='store_true',
                        help='advance after alignment, place 3cm cube on the doorway line segment, retreat and verify')
    parser.add_argument('--drop-height-floor-cm', type=float, default=1.70,
                        help='gripper tip height above floor at cube release (default 1.70cm for 3cm cube)')
    parser.add_argument('--fwd-step-cm', type=float, default=3.15,
                        help='default forward stride per 0.10s speed=40 pulse on ras2')
    parser.add_argument('--prepare-camera', action='store_true')
    parser.add_argument('--after-pick', action='store_true',
                        help='reposition joints 5->4->3->6 smoothly after external pick without touching gripper servo 1')
    parser.add_argument('--pre-turn-deg', type=float, default=0.0,
                        help='blind in-place rotation (deg, +CCW/-CW) before surveying to compensate for prior pick yaw')
    parser.add_argument('--move', action='store_true')
    return run(parser.parse_args())


if __name__ == '__main__':
    raise SystemExit(main())
