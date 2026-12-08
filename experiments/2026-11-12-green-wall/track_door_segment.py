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
    'front': (1500, 1300, 1700),
    'right': (1500, 1300, 1100, 950),
    'left': (1500, 1700, 1900, 2050),
    'back': (1500, 1100, 1900),
}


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
    """Direct RGB doorway-segment aligner using face_align.py's orbit-and-center law."""

    def __init__(self, *, stop_distance_m=.40, yaw_tol_deg=5.0, lat_tol_m=.032, dist_tol_m=.035):
        self.stop_distance_m = stop_distance_m
        self.yaw_tol_deg = yaw_tol_deg
        self.lat_tol_m = lat_tol_m
        self.dist_tol_m = dist_tol_m
        self.duration = {'turn': .075, 'lat': .14, 'fwd': .10}
        self.last = None
        self.last_seg = None
        self.settled_ok = 0
        self.lost_streak = 0
        self.fwd_recoveries = 0

    def _target_dist(self, seg):
        return max(self.stop_distance_m, .72 * seg['width_m'])

    def _adapt_duration(self, seg):
        if self.last is None:
            return
        mode, before = self.last
        target_d = self._target_dist(seg)
        current = {'turn': seg['cx_px'], 'lat': seg['yaw_err_deg'], 'fwd': seg['distance_m']}[mode]
        dead = {'turn': 4.0, 'lat': 0.8, 'fwd': 0.004}[mode]
        max_dur = {'turn': .14, 'lat': .22, 'fwd': .18}[mode]
        if abs(current - before) < dead:
            self.duration[mode] = min(max_dur, self.duration[mode] + .025)
        elif mode in ('turn', 'lat') and before * current < 0:
            self.duration[mode] = max(.045, self.duration[mode] - .025)
        elif mode == 'fwd' and (before - target_d) * (current - target_d) < 0:
            self.duration[mode] = max(.045, self.duration[mode] - .025)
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
            if prev_mode == 'fwd' or prev['distance_m'] < self._target_dist(prev) + .04:
                self.fwd_recoveries += 1
                return 'fwd', -1, .10, 'recover_retreat'
            turn_sign = -1 if prev['cx_px'] >= 0 else 1
            return 'turn', turn_sign, .075, 'recover_turn'

        self.lost_streak = 0
        self._adapt_duration(seg)
        self.last_seg = seg

        cx = seg['cx_px']
        yaw = seg['yaw_err_deg']
        dist = seg['distance_m']
        lat = seg['lateral_m']
        target_dist = self._target_dist(seg)

        # 1. Keep the doorway gap centered in the front camera so both jambs stay visible.
        if abs(cx) > 70.0 or abs(seg['bearing_deg']) > 12.0:
            sign = -1 if cx > 0 else 1
            dur = min(.14, max(self.duration['turn'], abs(seg['bearing_deg']) / 130.))
            self.last = ('turn', cx)
            self.settled_ok = 0
            return 'turn', sign, dur, 'center_gap_in_view'

        # 2. If too close to the wall while still tilted, step back so both jambs stay in view.
        if dist < target_dist - .03 and abs(yaw) > self.yaw_tol_deg + 1.5:
            self.last = ('fwd', dist)
            self.settled_ok = 0
            return 'fwd', -1, self.duration['fwd'], 'retreat_for_orbit_clearance'

        # 3. Orbit sideways until the chassis is perpendicular to the doorway line segment.
        if abs(yaw) > self.yaw_tol_deg:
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
            return 'lat', sign, min(.14, self.duration['lat']), 'fine_center_lateral'
        if abs(seg['bearing_deg']) > 6.5:
            sign = 1 if seg['bearing_deg'] > 0 else -1
            self.last = ('turn', cx)
            self.settled_ok = 0
            return 'turn', sign, .055, 'fine_center_turn'

        # 5. Adjust range straight along the doorway normal to target_dist.
        if abs(dist - target_dist) > self.dist_tol_m and not (self.fwd_recoveries >= 2 and dist <= target_dist + .06):
            sign = 1 if dist > target_dist else -1
            self.last = ('fwd', dist)
            self.settled_ok = 0
            return 'fwd', sign, self.duration['fwd'], 'adjust_standoff_distance'

        self.settled_ok += 1
        if self.settled_ok >= 2:
            return None
        return 'hold', 0, 0., 'confirm_alignment'


def run(args):
    rig = args.rig
    if socket.gethostname() != rig:
        raise ValueError(f'expected {rig} to match the device hostname')

    sys.path.insert(0, str(args.runtime))
    import masterpi_control as control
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

    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=False)
    result = dict(
        robot=rig,
        mode='track_door_segment',
        direction=args.direction,
        stop_distance_m=args.stop_distance_cm / 100.,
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
            walls = wall_lines(blobs, proj, limit=2)
        except ValueError:
            walls = []
        front_walls = [w['wall_plane_m'] for w in walls if w['toward'][0] > .55]
        nearest_front = min(front_walls) if front_walls else None
        if seg is not None:
            entry = dict(label=label, pan=pan, t=round(time.monotonic() - started, 2), **seg)
            result['observations'].append(entry)
            print(
                f'{label} (pan={pan}): cx={seg["cx_px"]:+.1f}px yaw={seg["yaw_err_deg"]:+.1f}deg '
                f'dist={seg["distance_m"]:.3f}m lat={seg["lateral_m"]:+.3f}m w={seg["width_m"]:.3f}m',
                flush=True,
            )
        return seg, nearest_front

    def pulse(motors, mode, sign, duration, reason, *, obs_label=None):
        action = rig_action(axes, mode, sign)
        if mode == 'turn':
            speed = 35
        elif rig == 'ras2':
            speed = 40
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
                cap = CameraSource()
                pose = control.load_pose_state()
                if rig == 'ras2' and args.prepare_camera:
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
                    lead_pan = SURVEY_PANS[args.direction][-1]
                    for step in range(36):
                        seg, front_m = capture_and_detect(f'scan-{step:02d}', lead_pan)
                        if seg is not None:
                            found_seg, found_pan = seg, lead_pan
                            break
                        if front_m is not None and front_m < .16:
                            pulse(motors, 'fwd', -1, .12, 'scan_clear_front_wall')
                            continue
                        pulse(motors, 'turn', turn_sign, .09, 'scan_turn')
                if found_seg is None:
                    raise ValueError('no doorway gap found in the requested direction')

                # Phase 2: Bring the detected doorway segment straight ahead (pan=1500).
                if found_pan != PAN_CENTER:
                    bearing = found_seg['bearing_deg']
                    turn_sign = 1 if bearing > 0 else -1
                    set_camera(servo, pan=PAN_CENTER, wrist=SEARCH_WRIST)
                    est_turns = max(1, min(14, int(round(abs(bearing) / 8.0))))
                    seg = None
                    for step in range(est_turns + 10):
                        seg, front_m = capture_and_detect(f'bring-{step:02d}', PAN_CENTER)
                        if seg is not None:
                            break
                        if front_m is not None and front_m < .15:
                            pulse(motors, 'fwd', -1, .12, 'bring_clear_front_wall')
                            continue
                        pulse(motors, 'turn', turn_sign, .085, 'bring_gap_to_front')
                    if seg is None:
                        raise ValueError('could not bring detected doorway into front camera view')
                else:
                    seg = found_seg

                # Phase 3: Direct live visual-servoing orbit & perpendicular alignment (pan=1500).
                aligner = DoorSegmentAligner(
                    stop_distance_m=args.stop_distance_cm / 100.,
                    yaw_tol_deg=args.yaw_tol_deg,
                )
                last_cmd = None
                cur_label = result['observations'][-1]['label'] if result['observations'] else None
                for step in range(80):
                    if step > 0:
                        cur_label = f'align-{step:02d}'
                        seg, front_m = capture_and_detect(cur_label, PAN_CENTER)
                        if last_cmd is not None and seg is not None:
                            last_cmd['next_obs_label'] = cur_label
                    else:
                        front_m = None
                    decision = aligner.decide(seg)
                    if decision is None:
                        result['final_segment'] = seg
                        result['status'] = 'aligned_to_door_segment'
                        break
                    mode, sign, dur, reason = decision
                    if mode == 'hold':
                        last_cmd = None
                        continue
                    if mode == 'fwd' and sign > 0 and front_m is not None and front_m < .14:
                        raise ValueError('front wall too close to advance further')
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
    parser.add_argument('--stop-distance-cm', type=float, default=40.0)
    parser.add_argument('--yaw-tol-deg', type=float, default=5.0)
    parser.add_argument('--unwind', type=Path, help='reverse commands from a prior result.json to return near start')
    parser.add_argument('--place-on-door-line', action='store_true',
                        help='advance after alignment, place 3cm cube on the doorway line segment, retreat and verify')
    parser.add_argument('--drop-height-floor-cm', type=float, default=1.70,
                        help='gripper tip height above floor at cube release (default 1.70cm for 3cm cube)')
    parser.add_argument('--fwd-step-cm', type=float, default=3.15,
                        help='default forward stride per 0.10s speed=40 pulse on ras2')
    parser.add_argument('--prepare-camera', action='store_true')
    parser.add_argument('--move', action='store_true')
    return run(parser.parse_args())


if __name__ == '__main__':
    raise SystemExit(main())
