#!/usr/bin/env python3
"""End-to-end MasterPi runner: pick up a 3cm red block, find the doorway, and place it on the doorway line segment.

Stage 1: Reuses MasterPi/tools/red_block_20261112/task_runner.py (search -> track -> approach -> pick)
         with a wooden-floor-safe vivid-red detector override (LAB A>=175 & high-chroma red HSV).
Stage 2: Invokes track_door_segment.py (--direction right --stop-distance-cm 44.0 --prepare-camera --move --place-on-door-line)
         to find the doorway segment, align perpendicular & centered, place the carried block on the doorway line,
         retreat, and capture verification photos.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

import cv2
import numpy as np


def install_vivid_red_detector(camera_mod, search_mod, track_mod, precision_mod) -> None:
    """Install a high-chroma red detector that rejects reddish-brown wooden floors."""
    kernel = np.ones((3, 3), np.uint8)

    def _vivid_mask(frame):
        blurred = cv2.GaussianBlur(frame, (3, 3), 3)
        lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = (
            (lab[:, :, 1] >= 175)
            & (((hsv[:, :, 0] >= 164) | (hsv[:, :, 0] <= 8))
               & (hsv[:, :, 1] >= 135)
               & (hsv[:, :, 2] >= 120))
        ).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return mask

    def detect_vivid_red_blob(
        frame,
        *,
        min_area: int = camera_mod.MIN_BLOB_AREA,
        crop_left: int = 100,
        edge_frac: float = 0.15,
        min_edge_area: int = 3000,
    ):
        mask = _vivid_mask(frame)
        if crop_left > 0:
            mask[:, :crop_left] = 0
        blob = camera_mod._best_blob_from_mask(
            mask,
            min_area=max(260, int(min_area * 0.45)),
            crop_left=crop_left,
            edge_frac=edge_frac,
            min_edge_area=min_edge_area,
        )
        camera_mod.record_detection(
            frame,
            color="red",
            blob=blob,
            detector="vivid_red_wood_floor",
            min_area=min_area,
            crop_left=crop_left,
        )
        return blob

    def detect_vivid_red_suspicion(frame, *, min_area: int = 120):
        mask = _vivid_mask(frame)
        return camera_mod._largest_red_suspicion_from_mask(mask, min_area=min_area)

    camera_mod.detect_red_blob = detect_vivid_red_blob
    camera_mod.detect_red_suspicion = detect_vivid_red_suspicion
    search_mod.detect_red_blob = detect_vivid_red_blob
    search_mod.detect_red_suspicion = detect_vivid_red_suspicion
    track_mod.detect_red_blob = detect_vivid_red_blob
    precision_mod._default_detect_red_blob = detect_vivid_red_blob


def save_snapshot(path: Path, url: str = "http://127.0.0.1:8080/snapshot") -> None:
    try:
        with urllib.request.urlopen(url, timeout=3.0) as resp:
            path.write_bytes(resp.read())
    except Exception as exc:
        print(f"warn: could not save snapshot {path.name}: {exc}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="directory for combined pick + doorway placement artifacts")
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--ras2-optics", type=Path, required=True)
    parser.add_argument("--direction", choices=("front", "back", "left", "right"), default="right")
    parser.add_argument("--stop-distance-cm", type=float, default=44.0)
    parser.add_argument("--target-color", choices=("red", "blue", "yellow"), default="red")
    parser.add_argument("--skip-pick", action="store_true")
    args = parser.parse_args()

    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=False)

    if not args.skip_pick:
        sys.path.insert(0, str(args.ras2_optics))
        import camera as camera_mod
        import physical_state_machine_reference as precision_mod
        import pick as pick_mod
        import search as search_mod
        import task_runner
        import track as track_mod
        from robot import Robot

        if args.target_color == "red":
            install_vivid_red_detector(camera_mod, search_mod, track_mod, precision_mod)
        # Absorb ustreamer 15fps pipeline latency so body-align and fine-x never act on stale frames.
        precision_mod.CAMERA_DELAY_SECONDS = max(0.35, float(getattr(precision_mod, "CAMERA_DELAY_SECONDS", 0.12)))
        precision_mod.SERVO_SETTLE_SECONDS = max(0.20, float(getattr(precision_mod, "SERVO_SETTLE_SECONDS", 0.08)))
        precision_mod.FINAL_X_MAX_ITERATIONS = max(
            48, int(getattr(precision_mod, "FINAL_X_MAX_ITERATIONS", 24))
        )

        robot = Robot(dry_run=False)
        _orig_drive = robot.drive

        def _settled_drive(*d_args, **d_kwargs):
            res = _orig_drive(*d_args, **d_kwargs)
            time.sleep(0.35)
            return res

        robot.drive = _settled_drive

        def handle_signal(signum, _frame):
            try:
                pick_mod.invalidate_pick_plan()
                robot.stop()
            finally:
                raise SystemExit(128 + signum)

        signal.signal(signal.SIGINT, handle_signal)
        signal.signal(signal.SIGTERM, handle_signal)
        robot.stop()
        print(json.dumps({"stage": "pick", "probe": robot.probe()}, sort_keys=True), flush=True)
        pick_code = task_runner.run_grasp_task(
            robot,
            target_color=args.target_color,
            search_seconds=30.0,
            track_seconds=3.0,
            start_stage="search",
        )
        robot.stop()
        lease = getattr(robot, "_actuator_lease", None)
        if lease is not None:
            try:
                lease.__exit__(None, None, None)
            except Exception:
                pass
            robot._actuator_lease = None
        close_fn = getattr(robot, "close", None)
        if callable(close_fn):
            close_fn()
        time.sleep(0.4)
        save_snapshot(out_dir / "post_pick_check.jpg")
        if pick_code != 0:
            print(json.dumps({"stage": "pick", "status": "failed", "code": pick_code}), flush=True)
            return 1
        print(json.dumps({"stage": "pick", "status": "ok"}), flush=True)

    door_script = Path(__file__).resolve().parent / "track_door_segment.py"
    door_out = out_dir / "door_place"
    cmd = [
        sys.executable,
        str(door_script),
        str(door_out),
        "--rig", "ras2",
        "--runtime", str(args.runtime),
        "--ras2-optics", str(args.ras2_optics),
        "--direction", args.direction,
        "--stop-distance-cm", str(args.stop_distance_cm),
        "--prepare-camera",
        "--move",
        "--place-on-door-line",
    ]
    print("STAGE 2:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
