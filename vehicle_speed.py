#!/usr/bin/env python
"""Estimate vehicle speeds in a road video.

Usage:  python vehicle_speed.py videos/<clip>.mp4 [--calib calibrations/<clip>.json]

Needs a road calibration for the video; create one with
    python calibrate.py videos/<clip>.mp4
Writes <clip>_speed.mp4 (annotated video) and <clip>_speed_log.csv.
"""
import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict, deque

import cv2
import numpy as np
from ultralytics import YOLO

MODEL_PATH = "yolo26m.pt"     # YOLO26 Medium: accurate detection, stable tracking
CALIB_DIR  = "calibrations"

VEHICLE_CLASSES = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}

BEV_SCALE = 18  # bird's-eye-view px per metre (resolution of the warp)

MIN_TRACK_FRAMES  = 8      # frames a vehicle must be tracked before showing speed
SPEED_WINDOW_S    = 1.0    # fit velocity over this much recent motion
MIN_FIT_SPAN_S    = 0.5    # need at least this much history to fit
MIN_FIT_POINTS    = 4
EDGE_MARGIN_PX    = 10     # boxes this close to left/right/bottom edge are cut off
MAX_PLAUSIBLE_KPH = 200    # reject position jumps / fits faster than this
MIN_MOVING_KPH    = 2      # below this a vehicle counts as stopped (no speed bar)
DISPLAY_ALPHA     = 0.3    # EMA weight of a new fit in the displayed number
STALE_S           = 0.5    # hide a speed not refreshed for this long

SPEED_GREEN  = 60
SPEED_YELLOW = 100
GREY = (180, 180, 180)


# ── Calibration ───────────────────────────────────────────────────────────────

def build_bev_transform(src_pts, road_width_m, visible_len_m, scale):
    """Return (M, Minv, bev_w, bev_h) for a perspective → bird's-eye warp."""
    bev_w = int(road_width_m  * scale)
    bev_h = int(visible_len_m * scale)
    dst = np.float32([
        [0,     0    ],
        [bev_w, 0    ],
        [bev_w, bev_h],
        [0,     bev_h],
    ])
    M    = cv2.getPerspectiveTransform(src_pts, dst)
    Minv = cv2.getPerspectiveTransform(dst, src_pts)
    return M, Minv, bev_w, bev_h


def load_calibration(video_path, calib_path=None):
    """Load the road regions for a video and build their transforms."""
    stem = os.path.splitext(os.path.basename(video_path))[0]
    calib_path = calib_path or os.path.join(CALIB_DIR, f"{stem}.json")
    if not os.path.exists(calib_path):
        sys.exit(f"No calibration for '{video_path}' (looked for {calib_path}).\n"
                 f"Create one with:  python calibrate.py {video_path}")
    with open(calib_path) as f:
        calib = json.load(f)

    regions = []
    for r in calib["regions"]:
        pts = np.float32(r["points"])
        M, _, _, _ = build_bev_transform(pts, r["width_m"], r["length_m"], BEV_SCALE)
        regions.append({"name": r["name"], "poly": pts.reshape(-1, 1, 2), "M": M})
    print(f"Calibration: {calib_path} ({', '.join(r['name'] for r in regions)})")
    return regions, tuple(calib.get("frame_size", ()))


def find_region(regions, pt):
    """Return the first region whose quad contains pt, or None."""
    for reg in regions:
        if cv2.pointPolygonTest(reg["poly"], (float(pt[0]), float(pt[1])), False) >= 0:
            return reg
    return None


def to_metres(M, pt):
    """Image point → road-plane coordinates in metres."""
    t = cv2.perspectiveTransform(np.float32([[pt]]), M)
    return float(t[0, 0, 0]) / BEV_SCALE, float(t[0, 0, 1]) / BEV_SCALE


# ── Speed estimation ──────────────────────────────────────────────────────────

class Track:
    """Road-plane position history and speed estimate for one tracked vehicle."""

    def __init__(self):
        self.cls_name = "Vehicle"
        self.frames = 0
        self.region = None
        self.points = deque()          # (t, x_m, y_m)
        self.display_kph = None
        self.last_fit_t = None
        self.speeds = []               # every fitted speed, for the summary
        self.region_counts = defaultdict(int)

    def add(self, t, region_name, x, y):
        """Add an observation; returns the new fitted speed in km/h or None."""
        if region_name != self.region:            # switched carriageway: start over
            self.region = region_name
            self.points.clear()
        if self.points:                           # reject teleports (ID swaps, glitches)
            t0, x0, y0 = self.points[-1]
            if math.hypot(x - x0, y - y0) / (t - t0) * 3.6 > MAX_PLAUSIBLE_KPH:
                return None
        self.points.append((t, x, y))
        while self.points and self.points[0][0] < t - SPEED_WINDOW_S:
            self.points.popleft()

        if len(self.points) < MIN_FIT_POINTS or t - self.points[0][0] < MIN_FIT_SPAN_S:
            return None
        arr = np.array(self.points)
        ts = arr[:, 0] - arr[:, 0].mean()
        vx = np.polyfit(ts, arr[:, 1], 1)[0]      # least-squares slope, m/s
        vy = np.polyfit(ts, arr[:, 2], 1)[0]
        kph = math.hypot(vx, vy) * 3.6
        if kph > MAX_PLAUSIBLE_KPH:
            return None

        self.speeds.append(kph)
        self.region_counts[region_name] += 1
        self.last_fit_t = t
        self.display_kph = kph if self.display_kph is None else (
            DISPLAY_ALPHA * kph + (1 - DISPLAY_ALPHA) * self.display_kph)
        return kph

    def shown_speed(self, t):
        """Speed to draw now, or None if not yet trustworthy / stale."""
        if (self.display_kph is None or self.frames < MIN_TRACK_FRAMES
                or t - self.last_fit_t > STALE_S):
            return None
        return self.display_kph


# ── Drawing ───────────────────────────────────────────────────────────────────

def speed_color(kph):
    if kph < SPEED_GREEN:
        return (0, 220, 0)          # green
    elif kph < SPEED_YELLOW:
        return (0, 200, 255)        # yellow-orange
    else:
        return (0, 50, 255)         # red


def draw_label(frame, text, pos, color, font_scale=0.6, thickness=2):
    """Draw a filled-background label on the frame."""
    x, y = int(pos[0]), int(pos[1])
    (tw, th), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_DUPLEX, font_scale, thickness)
    pad = 4
    cv2.rectangle(frame,
                  (x - pad, y - th - pad),
                  (x + tw + pad, y + baseline + pad),
                  (20, 20, 20), -1)
    cv2.putText(frame, text, (x, y),
                cv2.FONT_HERSHEY_DUPLEX, font_scale, color, thickness,
                cv2.LINE_AA)


def draw_legend(frame, height):
    for i, (label, colour) in enumerate([
        (f"< {SPEED_GREEN} km/h", (0, 220, 0)),
        (f"{SPEED_GREEN}-{SPEED_YELLOW} km/h", (0, 200, 255)),
        (f"> {SPEED_YELLOW} km/h", (0, 50, 255)),
    ]):
        y_leg = height - 80 + i * 26
        cv2.rectangle(frame, (12, y_leg - 14), (32, y_leg + 4), colour, -1)
        cv2.putText(frame, label, (38, y_leg), cv2.FONT_HERSHEY_DUPLEX,
                    0.55, (230, 230, 230), 1, cv2.LINE_AA)


# ── Main loop ─────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?", default="video.mp4")
    ap.add_argument("--calib", help="calibration JSON (default: calibrations/<video name>.json)")
    args = ap.parse_args()

    # Name the outputs after the input, e.g. videos/highway.mp4 -> highway_speed.mp4
    name      = os.path.splitext(os.path.basename(args.video))[0]
    video_out = f"{name}_speed.mp4"
    log_csv   = f"{name}_speed_log.csv"

    regions, calib_size = load_calibration(args.video, args.calib)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"Cannot open '{args.video}'.")

    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video: {width}×{height} @ {fps:.1f} fps | {total} frames "
          f"({total/fps:.1f} s)")
    if calib_size and tuple(calib_size) != (width, height):
        print(f"WARNING: calibration was made on {calib_size[0]}×{calib_size[1]} frames, "
              f"video is {width}×{height}; speeds will be wrong.")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(video_out, fourcc, fps, (width, height))

    model = YOLO(MODEL_PATH)
    print(f"Model loaded: {MODEL_PATH}")

    tracks = defaultdict(Track)
    frame_idx = 0

    print("Processing frames…")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        t = frame_idx / fps
        if frame_idx % 30 == 0:
            pct = frame_idx / total * 100 if total else 0
            print(f"  {frame_idx}/{total} frames ({pct:.0f}%)")

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=list(VEHICLE_CLASSES.keys()),
            imgsz=1280,  # higher resolution for detecting distant cars
            conf=0.45,   # filters out false positives
            iou=0.50,    # tighter, more accurate bounding boxes
            verbose=False,
        )

        boxes = results[0].boxes
        if boxes is not None and boxes.id is not None:
            for box, tid, cls_id in zip(boxes.xyxy.cpu().numpy(),
                                        boxes.id.cpu().numpy(),
                                        boxes.cls.cpu().numpy()):
                tr = tracks[int(tid)]
                tr.cls_name = VEHICLE_CLASSES.get(int(cls_id), "Vehicle")
                tr.frames += 1

                x1, y1, x2, y2 = box
                # Bottom-centre of the box ≈ where the tyres touch the road
                foot = ((x1 + x2) / 2, y2)

                # A box cut off by the frame edge has a wrong bottom-centre
                cut_off = (x1 < EDGE_MARGIN_PX or x2 > width - EDGE_MARGIN_PX
                           or y2 > height - EDGE_MARGIN_PX)
                region = None if cut_off else find_region(regions, foot)
                if region is not None:
                    tr.add(t, region["name"], *to_metres(region["M"], foot))

                kph = tr.shown_speed(t)
                color = speed_color(kph) if kph is not None else GREY
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                label = f"{tr.cls_name} ({kph:.0f} km/h)" if kph is not None else tr.cls_name
                draw_label(frame, label, (x1, y1 - 6), color)

                if kph is not None and kph >= MIN_MOVING_KPH:
                    bar_len = int((x2 - x1) * min(kph / SPEED_YELLOW, 1.0))
                    bar_y   = int(y2) + 4
                    cv2.rectangle(frame, (int(x1), bar_y),
                                  (int(x1) + bar_len, bar_y + 5), color, -1)

        draw_legend(frame, height)
        out.write(frame)

    cap.release()
    out.release()
    print(f"\nDone!  Output saved → {video_out}")

    with open(log_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["track_id", "class", "region", "frames_tracked",
                         "speed_samples", "median_kph", "p90_kph"])
        for tid in sorted(tracks):
            tr = tracks[tid]
            if not tr.speeds:
                continue
            region = max(tr.region_counts, key=tr.region_counts.get)
            writer.writerow([
                tid, tr.cls_name, region, tr.frames, len(tr.speeds),
                round(float(np.median(tr.speeds)), 1),
                round(float(np.percentile(tr.speeds, 90)), 1),
            ])
    print(f"Speed log saved → {log_csv}")


if __name__ == "__main__":
    main()
