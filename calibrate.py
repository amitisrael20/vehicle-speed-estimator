#!/usr/bin/env python
"""Interactive road calibration for vehicle_speed.py.

Usage:  python calibrate.py videos/<clip>.mp4 [--frame N]

Click the 4 corners of a stretch of road whose real-world size you know
(any click order works). Then press:
    n   finish this region (you'll be asked for its size in the terminal)
    u   undo the last point
    s   save and quit
    q   quit without saving

Each region should cover traffic moving in one direction, e.g. one
carriageway. Width is measured across the road, length along it.
Saves calibrations/<clip>.json and a preview image next to it.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

LANE_WIDTH_M = 3.75
CALIB_DIR = "calibrations"
COLOURS = [(0, 220, 0), (0, 200, 255), (255, 120, 0), (255, 0, 255), (0, 255, 255)]


def order_quad(pts):
    """Order 4 points as far-left, far-right, near-right, near-left.

    'Far' = the two points highest in the image (smallest y).
    """
    pts = sorted(pts, key=lambda p: p[1])
    far = sorted(pts[:2], key=lambda p: p[0])
    near = sorted(pts[2:], key=lambda p: p[0])
    return [far[0], far[1], near[1], near[0]]


def ask_float(prompt, default=None):
    while True:
        raw = input(prompt).strip()
        if not raw and default is not None:
            return default
        try:
            value = float(raw)
            if value > 0:
                return value
        except ValueError:
            pass
        print("  Please enter a positive number.")


def ask_region_details(index):
    name = input(f"Region {index + 1} name [region{index + 1}]: ").strip() or f"region{index + 1}"
    raw = input("Width across the road: number of lanes (e.g. 3) or metres with 'm' (e.g. 11.5m): ").strip()
    while True:
        try:
            if raw.lower().endswith("m"):
                width_m = float(raw[:-1])
            else:
                width_m = int(raw) * LANE_WIDTH_M
            if width_m > 0:
                break
        except ValueError:
            pass
        raw = input("  Enter lanes (e.g. 3) or metres (e.g. 11.5m): ").strip()
    length_m = ask_float("Length along the road between far and near edge (m): ")
    print(f"  -> {name}: {width_m:.2f} m wide, {length_m:.1f} m long")
    return name, width_m, length_m


def draw(frame, regions, current):
    img = frame.copy()
    for i, reg in enumerate(regions):
        colour = COLOURS[i % len(COLOURS)]
        poly = np.int32(reg["points"])
        cv2.polylines(img, [poly], True, colour, 2, cv2.LINE_AA)
        cx, cy = poly.mean(axis=0).astype(int)
        cv2.putText(img, f"{reg['name']} ({reg['width_m']:.1f}x{reg['length_m']:.0f} m)",
                    (cx - 80, cy), cv2.FONT_HERSHEY_DUPLEX, 0.8, colour, 2, cv2.LINE_AA)
    colour = COLOURS[len(regions) % len(COLOURS)]
    for p in current:
        cv2.circle(img, tuple(p), 6, colour, -1, cv2.LINE_AA)
    if len(current) >= 2:
        pts = order_quad(current) if len(current) == 4 else current
        cv2.polylines(img, [np.int32(pts)], len(current) == 4, colour, 2, cv2.LINE_AA)
    help_text = f"Region {len(regions) + 1}: {len(current)}/4 points | n=next  u=undo  s=save  q=quit"
    cv2.rectangle(img, (0, 0), (img.shape[1], 40), (20, 20, 20), -1)
    cv2.putText(img, help_text, (12, 28), cv2.FONT_HERSHEY_DUPLEX, 0.8,
                (230, 230, 230), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--frame", type=int, default=0, help="frame number to calibrate on (default 0)")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        sys.exit(f"Cannot open '{args.video}'.")
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit(f"Cannot read frame {args.frame} of '{args.video}'.")
    h, w = frame.shape[:2]

    stem = os.path.splitext(os.path.basename(args.video))[0]
    out_json = os.path.join(CALIB_DIR, f"{stem}.json")
    if os.path.exists(out_json):
        if input(f"{out_json} exists. Overwrite? [y/N] ").strip().lower() != "y":
            sys.exit("Aborted.")

    regions, current = [], []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(current) < 4:
            current.append([int(np.clip(x, 0, w - 1)), int(np.clip(y, 0, h - 1))])

    win = "calibrate - click 4 road corners per region"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, min(w, 1600), int(min(w, 1600) * h / w))
    cv2.setMouseCallback(win, on_mouse)
    print(__doc__)

    while True:
        cv2.imshow(win, draw(frame, regions, current))
        key = cv2.waitKey(30) & 0xFF
        if key == ord("u") and current:
            current.pop()
        elif key == ord("n"):
            if len(current) != 4:
                print(f"Need 4 points, have {len(current)}.")
                continue
            name, width_m, length_m = ask_region_details(len(regions))
            regions.append({"name": name, "points": order_quad(current),
                            "width_m": round(width_m, 3), "length_m": round(length_m, 3)})
            current.clear()  # in place: the mouse callback holds this list
        elif key == ord("s"):
            if len(current) == 4:
                print("Finish the current region with 'n' first (or undo its points).")
                continue
            if not regions:
                print("No regions yet.")
                continue
            break
        elif key == ord("q") or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            cv2.destroyAllWindows()
            sys.exit("Quit without saving.")

    os.makedirs(CALIB_DIR, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump({"video": os.path.basename(args.video), "frame_size": [w, h],
                   "regions": regions}, f, indent=2)
    preview = os.path.join(CALIB_DIR, f"{stem}_preview.png")
    cv2.imwrite(preview, draw(frame, regions, []))
    cv2.destroyAllWindows()
    print(f"Saved {out_json} ({len(regions)} region(s)); preview: {preview}")


if __name__ == "__main__":
    main()
