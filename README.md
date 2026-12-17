# Vehicle Speed Estimator

Estimates vehicle speeds in road video using YOLO26 detection, ByteTrack tracking and a
bird's-eye-view (perspective) transform of the road.

## Setup

```bash
uv sync                      # installs ultralytics (+ OpenCV, PyTorch)
```

`yolo26m.pt` is downloaded automatically on first run.

## Usage

1. **Calibrate the camera view** (once per camera angle):

   ```bash
   python calibrate.py videos/<clip>.mp4
   ```

   Click the 4 corners of a stretch of road per direction of traffic, press `n`, then enter
   its width (lanes, or metres like `11.5m`) and its length along the road in metres. Press `s`
   to save `calibrations/<clip>.json`. Lane markings help: on highways a dashed line + gap is
   typically 12 m (3 m line + 9 m gap); check local standards.

2. **Run**:

   ```bash
   python vehicle_speed.py videos/<clip>.mp4            # uses calibrations/<clip>.json
   python vehicle_speed.py other.mp4 --calib calibrations/<clip>.json   # reuse a calibration
   ```

   Outputs `<clip>_speed.mp4` (annotated) and `<clip>_speed_log.csv`:

   | column | meaning |
   |---|---|
   | `region` | calibrated road region the vehicle was mostly in |
   | `speed_samples` | number of speed fits for the vehicle |
   | `median_kph` | typical speed |
   | `p90_kph` | 90th-percentile speed (robust "top speed") |

## How speed is measured

- The bottom-centre of each box (where tyres meet the road) is mapped to metres on the road plane.
- Speed is the least-squares velocity over the last 1 s of positions — not a frame-to-frame
  difference — so detection jitter averages out.
- Positions are ignored when the box is cut off by the frame edge, is outside every calibrated
  region, or implies an impossible jump (> 200 km/h).
