#!/usr/bin/env python3
"""Unified end-to-end runner: latest GitHub ACT pick + multi-room doorway alignment & placement.

Stage 1 (from sim2real/unified-calibration-layer + PR #749):
  - Starts masterpi_robot_server.py on the Raspberry Pi with calibrated configs/real_robot/<rig>.json
  - Runs scripts/real_skill_test.py pick (SurveyApproach + FaceAligner 45-deg hysteresis + histmask-8k ACT)
  - Verifies finished=true and abort_reason=null before releasing the robot server (gripper stays CLOSED!)

Stage 2 (verified multi-room doorway segment tracker & door-line placer):
  - Runs experiments/2026-11-12-green-wall/track_door_segment.py on the Pi
  - Uses _mask_far_room_columns to ignore green walls in adjacent rooms visible through the doorway
  - Aligns perpendicular to the doorway line segment, advances to the threshold, and places the 3cm cube
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = Path('/Users/ihseung/.gemini/antigravity/scratch/ras1-out-of-fov-pick-20261208/models/solo-act-wide1-histmask-seg-step8000/actor')
DEFAULT_ACTOR_PYTHON = Path('/Users/ihseung/.gemini/antigravity/scratch/ras1-out-of-fov-pick-20261208/.act-venv/bin/python')

TARGET_HEADING_DEG = {
    'front': 0.0,
    'left': 90.0,
    'right': -90.0,
    'back': 180.0,
}


def wrap_deg(angle_deg: float) -> float:
    """Wrap angle in degrees to (-180, +180]."""
    a = (angle_deg + 180.0) % 360.0 - 180.0
    return 180.0 if a <= -180.0 else a


def estimate_pick_heading_deg(commands_jsonl: Path, cal_path: Path, rig: str) -> dict:
    """Integrate net chassis yaw (+CCW / -CW deg) executed during Stage 1 pick from commands.jsonl.

    Wheel convention (verified in scripts/real_pulse_bench.py):
      rotate-left  (+yaw, CCW): (-v, +v, -v, +v)
      rotate-right (-yaw, CW):  (+v, -v, +v, -v)
    """
    cal = json.loads(cal_path.read_text()) if cal_path.exists() else {}
    sim_no_motion = float(cal.get('sim_no_motion_max', 0.32))
    rot_scale = float(cal.get('pulse_scale', {}).get('rotate', 1.0))

    net_deg = 0.0
    left_pulses = 0
    right_pulses = 0
    total_eff_s = 0.0

    if commands_jsonl.exists():
        for line in commands_jsonl.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            reply = ((row.get('wall') or {}).get('reply') or {})
            if reply and reply.get('status') != 'applied':
                continue
            cmd = row.get('command') or {}
            wheels = cmd.get('wheels') or [0.0, 0.0, 0.0, 0.0]
            durs = cmd.get('duration_s') or [0.0, 0.0, 0.0, 0.0]
            if len(wheels) != 4 or any(abs(w) <= sim_no_motion for w in wheels):
                continue
            fl, fr, rl, rr = wheels
            s = (1 if fl > 0 else -1, 1 if fr > 0 else -1, 1 if rl > 0 else -1, 1 if rr > 0 else -1)
            if not (s[0] == s[2] == -s[1] == -s[3]):
                continue
            # (-1,+1,-1,+1) => rotate-left (+1 CCW); (+1,-1,+1,-1) => rotate-right (-1 CW).
            yaw_sign = -1 if s[0] > 0 else 1
            dur_sim = float(sum(float(d) for d in durs) / 4.0)
            if dur_sim <= 0.0:
                continue
            eff_dur = min(0.15, dur_sim * rot_scale)
            if rig == 'ras2':
                # Live wood-floor fit (0.055s=4.3deg, 0.110s=9.5deg; ras2.json 0.068s~5.5deg).
                step_deg = 94.5 * max(0.0, eff_dur - 0.010)
            elif rig == 'ras1':
                # Calibrated ras1.json bench (4.43 deg per 0.10s).
                step_deg = 44.3 * eff_dur
            else:
                step_deg = 60.0 * eff_dur
            net_deg += yaw_sign * step_deg
            total_eff_s += eff_dur
            if yaw_sign > 0:
                left_pulses += 1
            else:
                right_pulses += 1

    return dict(
        picked_heading_deg=round(wrap_deg(net_deg), 2),
        raw_integrated_deg=round(net_deg, 2),
        left_pulses=left_pulses,
        right_pulses=right_pulses,
        total_rotate_eff_s=round(total_eff_s, 3),
        rot_scale=rot_scale,
    )


def compute_door_search_plan(requested_direction: str, picked_heading_deg: float) -> dict:
    """Compute blind pre-turn angle + post-preturn survey direction to locate the ORIGINAL doorway."""
    target_deg = TARGET_HEADING_DEG[requested_direction]
    delta_deg = wrap_deg(target_deg - picked_heading_deg)
    return dict(
        requested_direction=requested_direction,
        target_heading_deg=target_deg,
        picked_heading_deg=round(picked_heading_deg, 2),
        pre_turn_deg=round(delta_deg, 2),
        stage2_direction='front',
    )

RIG_DEFAULTS = {
    'ras2': dict(
        ssh_user='ras2',
        host='ras2.local',
        ip='192.168.137.11',
        calibration='configs/real_robot/ras2_green_oof_v2.json',
        pi_sim2real='~/ugrp_sim2real',
        pi_door_dir='~/ras2-right-door-20261206',
        pi_optics='~/MasterPi/tools/red_block_20261112',
        stop_distance_cm=36.0,
        can_place=True,
        stage1_wb_temp=4000,
    ),
    'ras1': dict(
        ssh_user='ras1',
        host='192.168.137.186',
        ip='192.168.137.186',
        calibration='configs/real_robot/ras1.json',
        pi_sim2real='~/ugrp_sim2real',
        pi_door_dir='~/directed-door-20261205.g2sfV4',
        pi_lens='~/directed-door-20261205.g2sfV4/ras1-lens.json',
        stop_distance_cm=29.0,
        can_place=False,
        stage1_wb_temp=None,
    ),
}


def run_ssh(target: str, cmd: str, *, check: bool = True, timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(
        ['ssh', '-o', 'ConnectTimeout=8', target, cmd],
        check=check,
        text=True,
        capture_output=True,
        timeout=timeout,
    )


def sync_to_pi(rig: str, target: str, cfg: dict) -> None:
    """Sync latest calibration JSON, robot server, and multi-room doorway scripts to the Pi."""
    door_exp = REPO_ROOT / 'experiments' / '2026-11-12-green-wall'
    cal_file = REPO_ROOT / cfg['calibration']
    server_file = REPO_ROOT / 'scripts' / 'masterpi_robot_server.py'
    print(f'[sync] syncing calibration + doorway scripts to {target} ...', flush=True)
    subprocess.run(
        ['scp', '-o', 'ConnectTimeout=8', str(cal_file), f"{target}:{cfg['pi_sim2real']}/{cfg['calibration']}"],
        check=True,
    )
    subprocess.run(
        ['scp', '-o', 'ConnectTimeout=8', str(server_file), f"{target}:{cfg['pi_sim2real']}/scripts/masterpi_robot_server.py"],
        check=True,
    )
    subprocess.run(
        [
            'scp', '-o', 'ConnectTimeout=8',
            str(door_exp / 'ras1_door_observation.py'),
            str(door_exp / 'track_door_segment.py'),
            f"{target}:{cfg['pi_door_dir']}/experiments/2026-11-12-green-wall/",
        ],
        check=True,
    )
    print('[sync] done.', flush=True)


def stop_pi_daemons(target: str) -> None:
    """Stop ustreamer / ugrp-camera (system & user systemd) / stale masterpi_robot_server without opening the gripper."""
    run_ssh(
        target,
        "systemctl --user stop ugrp-camera.service 2>/dev/null || true; "
        "sudo -n systemctl stop ugrp-camera.service 2>/dev/null || true; "
        "pkill -TERM -f '[m]asterpi_robot_server.py' 2>/dev/null || true; "
        "pkill -TERM -f '[u]streamer' 2>/dev/null || true; "
        "sleep 0.8",
        check=False,
    )


def start_robot_server(target: str, cfg: dict, port: int, cam_port: int, log_name: str) -> None:
    stop_pi_daemons(target)
    cmd = (
        f"cd {cfg['pi_sim2real']} && "
        f"nohup python3 scripts/masterpi_robot_server.py "
        f"--board i2c --calibration {cfg['calibration']} "
        f"--port {port} --camera-port {cam_port} --log {shlex.quote(log_name)} "
        f"> /tmp/masterpi_robot_server.out 2>&1 < /dev/null &"
    )
    subprocess.run(['ssh', '-n', '-f', '-o', 'ConnectTimeout=8', target, cmd], check=True, timeout=20)
    print(f'[stage1] launched masterpi_robot_server.py on {target}', flush=True)
    # Wait for TCP command & camera ports to become ready.
    for _ in range(25):
        chk = run_ssh(
            target,
            f"python3 -c \"import socket; s=socket.create_connection(('127.0.0.1',{port}),0.5); s.close(); "
            f"s2=socket.create_connection(('127.0.0.1',{cam_port}),0.5); s2.close(); print('READY')\"",
            check=False,
        )
        if 'READY' in chk.stdout:
            print(f'[stage1] robot server READY on {target}:{port}/{cam_port}', flush=True)
            return
        time.sleep(0.4)
    tail = run_ssh(target, 'tail -n 30 /tmp/masterpi_robot_server.out', check=False).stdout
    raise RuntimeError(f'masterpi_robot_server.py did not become ready:\n{tail}')


def stop_robot_server(target: str) -> None:
    """Terminate masterpi_robot_server.py cleanly (I2CBoard.close stops wheels only; gripper stays clamped)."""
    run_ssh(target, "pkill -TERM -f '[m]asterpi_robot_server.py' 2>/dev/null || true; sleep 0.8", check=False)


def run_stage1_pick(args, cfg: dict, target: str, host: str, out_dir: Path) -> dict:
    pick_out = out_dir / 'stage1_pick'
    env = os.environ.copy()
    env['PYTHONPATH'] = str(REPO_ROOT) + (':' + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    env['UGRP_SEG5_SIM_RIM'] = '1'
    if not args.front_only:
        env['UGRP_SURVEY_LOOK_DOWN'] = '1'
        env['UGRP_SURVEY_FAR_HANDOVER'] = '1'
    if args.rig == 'ras1':
        env.setdefault('UGRP_FACE_ALIGN_TARGET_M', '0.198')
        env.setdefault('UGRP_FACE_ALIGN_CX_TARGET', '305.0')
        env.setdefault('UGRP_FACE_ALIGN_CX_TOL_PX', '14.0')

    cmd = [
        str(args.actor_python),
        str(REPO_ROOT / 'scripts' / 'real_skill_test.py'),
        'pick',
        '--side', 'real',
        '--host', host,
        '--cmd-port', str(args.cmd_port),
        '--cam-port', str(args.cam_port),
        '--calibration', str(REPO_ROOT / cfg['calibration']),
        '--kind', args.kind,
        '--model', str(args.model),
        '--actor-python', str(args.actor_python),
        '--actor-threads', str(args.actor_threads),
        '--cap-s', str(args.pick_cap_s),
        '--out', str(pick_out),
    ]
    if args.front_only:
        cmd.extend(['--align-only-v1', 'far'])

    print('[stage1] running:', ' '.join(shlex.quote(c) for c in cmd), flush=True)
    if args.dry_run:
        return {'dry_run': True, 'cmd': cmd, 'finished': True, 'abort_reason': None}

    wb_temp = cfg.get('stage1_wb_temp')
    if wb_temp is not None:
        run_ssh(
            target,
            f'v4l2-ctl -d /dev/video0 -c white_balance_automatic=0 -c white_balance_temperature={int(wb_temp)} 2>/dev/null || true',
            check=False,
        )
    start_robot_server(target, cfg, args.cmd_port, args.cam_port, f'pick_door_{out_dir.name}.jsonl')
    try:
        subprocess.run(cmd, env=env, cwd=str(REPO_ROOT), check=False)
    finally:
        stop_robot_server(target)
        if wb_temp is not None:
            run_ssh(target, 'v4l2-ctl -d /dev/video0 -c white_balance_automatic=1 2>/dev/null || true', check=False)

    summary_path = pick_out / 'summary.json'
    if not summary_path.exists():
        raise RuntimeError(f'Stage 1 did not produce {summary_path}')
    summary = json.loads(summary_path.read_text())
    print(
        f"[stage1] finished={summary.get('finished')} abort_reason={summary.get('abort_reason')} "
        f"wall_s={summary.get('wall_s')}",
        flush=True,
    )
    return summary


def run_stage2_door(
    args,
    cfg: dict,
    target: str,
    out_dir: Path,
    *,
    after_pick: bool,
    search_plan: dict | None = None,
) -> dict:
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    pi_out = f"{cfg['pi_door_dir']}/pick-door-{args.rig}-{stamp}"
    stop_cm = args.stop_distance_cm if args.stop_distance_cm is not None else cfg['stop_distance_cm']
    stage2_dir = search_plan['stage2_direction'] if search_plan else args.direction
    pre_turn_deg = float(search_plan['pre_turn_deg']) if search_plan else 0.0

    parts = [
        'python3',
        f"{cfg['pi_door_dir']}/experiments/2026-11-12-green-wall/track_door_segment.py",
        pi_out,
        '--rig', args.rig,
        '--runtime', f"{cfg['pi_sim2real']}/scripts",
        '--direction', stage2_dir,
        '--stop-distance-cm', f'{stop_cm:.1f}',
        '--prepare-camera',
        '--move',
    ]
    if after_pick:
        parts.append('--after-pick')
    if abs(pre_turn_deg) >= 8.0:
        parts.extend(['--pre-turn-deg', f'{pre_turn_deg:.2f}'])
    if args.rig == 'ras2':
        parts.extend(['--ras2-optics', cfg['pi_optics']])
        if not args.no_place:
            parts.extend(['--place-on-door-line', '--drop-height-floor-cm', f'{args.drop_height_floor_cm:.2f}'])
    else:
        parts.extend(['--lens', cfg['pi_lens']])

    remote_cmd = ' '.join(parts)
    print(f'[stage2] ssh {target}: {remote_cmd}', flush=True)
    if args.dry_run:
        return {'dry_run': True, 'remote_cmd': remote_cmd, 'status': 'dry_run'}

    proc = subprocess.run(['ssh', '-o', 'ConnectTimeout=8', target, remote_cmd], text=True)
    # Download result.json and key verification frames back to Mac out_dir.
    stage2_dir = out_dir / 'stage2_door'
    stage2_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(['scp', '-o', 'ConnectTimeout=8', f'{target}:{pi_out}/result.json', str(stage2_dir / 'result.json')], check=False)
    for pattern, dest in (
        ('seg-*post-place-verify*-0.jpg', 'post_place_verify.jpg'),
        ('seg-*align-*-0.jpg', 'final_align.jpg'),
    ):
        found = run_ssh(target, f'ls -1 {pi_out}/{pattern} 2>/dev/null | tail -n 1', check=False).stdout.strip()
        if found:
            subprocess.run(['scp', '-o', 'ConnectTimeout=8', f'{target}:{found}', str(stage2_dir / dest)], check=False)

    res_path = stage2_dir / 'result.json'
    result = json.loads(res_path.read_text()) if res_path.exists() else {'status': 'unknown', 'returncode': proc.returncode}
    result['returncode'] = proc.returncode
    result['pi_out'] = pi_out
    return result


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rig', choices=('ras2', 'ras1'), default='ras2')
    p.add_argument('--host', help='Pi hostname or IP (default: ras2.local for ras2, 192.168.137.186 for ras1)')
    p.add_argument('--direction', choices=('right', 'left', 'front', 'back'), default='right')
    p.add_argument('--kind', choices=('red', 'cyan'), default='red')
    p.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    p.add_argument('--actor-python', type=Path, default=DEFAULT_ACTOR_PYTHON)
    p.add_argument('--actor-threads', type=int, default=4)
    p.add_argument('--cmd-port', type=int, default=8765)
    p.add_argument('--cam-port', type=int, default=8766)
    p.add_argument('--pick-cap-s', type=int, default=150)
    p.add_argument('--stop-distance-cm', type=float, default=None)
    p.add_argument('--drop-height-floor-cm', type=float, default=1.70)
    p.add_argument('--front-only', action='store_true', help='use --align-only-v1 far instead of out-of-FOV SurveyApproach')
    p.add_argument('--no-place', action='store_true', help='stop after perpendicular alignment without releasing cube')
    p.add_argument('--stage1-only', action='store_true', help='run only Stage 1 block pick')
    p.add_argument('--stage2-only', action='store_true', help='skip pick and run only Stage 2 doorway alignment & placement')
    p.add_argument('--sync', action='store_true', help='sync latest calibration & doorway scripts to Pi before running')
    p.add_argument('--dry-run', action='store_true', help='print commands without connecting to the robot')
    p.add_argument('--out', type=Path, default=None)
    return p


def main() -> int:
    args = build_parser().parse_args()
    cfg = RIG_DEFAULTS[args.rig]
    host = args.host or cfg['host']
    target = f"{cfg['ssh_user']}@{host}"
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    out_dir = args.out or (REPO_ROOT.parent / 'runs' / f'pick-and-door-{args.rig}-{stamp}')
    out_dir.mkdir(parents=True, exist_ok=True)

    overall = {'rig': args.rig, 'host': host, 'direction': args.direction, 'out_dir': str(out_dir)}

    if args.sync and not args.dry_run:
        sync_to_pi(args.rig, target, cfg)

    heading_info = None
    search_plan = None
    if not args.stage2_only:
        s1 = run_stage1_pick(args, cfg, target, host, out_dir)
        overall['stage1_pick'] = {
            k: s1.get(k) for k in ('finished', 'abort_reason', 'wall_s', 'dry_run')
        }
        if not s1.get('finished') or s1.get('abort_reason') is not None:
            overall['status'] = 'stage1_pick_failed'
            (out_dir / 'pipeline_summary.json').write_text(json.dumps(overall, indent=2) + '\n')
            print(json.dumps(overall, indent=2))
            return 1
        heading_info = estimate_pick_heading_deg(
            out_dir / 'stage1_pick' / 'commands.jsonl',
            REPO_ROOT / cfg['calibration'],
            args.rig,
        )
        search_plan = compute_door_search_plan(args.direction, heading_info['picked_heading_deg'])
        overall['heading_compensation'] = {'pick_odometry': heading_info, 'door_search_plan': search_plan}
        print(
            f"[heading] picked_heading={heading_info['picked_heading_deg']:+.1f}deg "
            f"(L={heading_info['left_pulses']}, R={heading_info['right_pulses']}) -> "
            f"target={args.direction}({search_plan['target_heading_deg']:+.0f}deg) => "
            f"pre_turn={search_plan['pre_turn_deg']:+.1f}deg, stage2_dir={search_plan['stage2_direction']}",
            flush=True,
        )

    if not args.stage1_only:
        s2 = run_stage2_door(
            args, cfg, target, out_dir, after_pick=not args.stage2_only, search_plan=search_plan,
        )
        overall['stage2_door'] = {
            k: s2.get(k) for k in ('status', 'returncode', 'battery_mv', 'pi_out', 'final_segment', 'place_plan', 'dry_run')
        }
        ok = s2.get('status') in ('aligned_to_door_segment', 'placed_on_door_line', 'dry_run')
        overall['status'] = s2.get('status') if ok else 'stage2_door_failed'
    else:
        overall['status'] = 'stage1_pick_ok'

    (out_dir / 'pipeline_summary.json').write_text(json.dumps(overall, indent=2) + '\n')
    print(json.dumps(overall, indent=2))
    return 0 if overall['status'] in ('aligned_to_door_segment', 'placed_on_door_line', 'stage1_pick_ok', 'dry_run') else 1


if __name__ == '__main__':
    raise SystemExit(main())
