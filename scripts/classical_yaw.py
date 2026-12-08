#!/usr/bin/env python3
"""Estimate scale-free yaw rate from the comma5k narrow road camera.

Method
------
Shi-Tomasi corners on ``fcamera.hevc``, tracked with pyramidal Lucas-Kanade
to a frame four steps later (about 0.2 s at 20 fps). RANSAC fits an
essential matrix to those tracks, and ``recoverPose`` turns the inliers
into a rotation. Yaw rate is that rotation's component about the calibrated
down axis, divided by the timestamp step. The translation from
``recoverPose`` is thrown away: monocular yaw rate does not need metric
scale, and this script does not estimate speed. A 5-frame median drops
isolated RANSAC spikes. There is no trained model and no VGGT.

The estimate is compared to the localizer course rate from
``inspect_comma5k.ground_truth_series``: the time derivative of
``atan2(v_east, v_north)``. Positive yaw is a right turn in both series.
Samples slower than 1 m/s are left out of the ground truth, same as the
inspect script.

Intrinsics
----------
``frame_info.safetensors``, ``localizer.safetensors``, and the rlog do not
store a camera matrix. They do store image size, ``device_type``, and (in
the rlog) ``narrowRoadCameraState.sensor``. This script uses the pinhole
model openpilot publishes for that hardware in ``common/transformations/camera.py``:

- 1928x1208 narrow road camera (comma three / 3X / four, AR0231 or OX03C10):
  focal length 2648 px, principal point at the image center, no distortion.
- 1344x760 (OS04C10 binned): focal length 1141.5 px.
- 1164x874 (neo / comma two): focal length 910 px.

Tracking runs at half the recorded resolution. The matrix is scaled with
the image, which does not change the pinhole yaw. Image size picks the
focal length, so a rlog sensor value of ``unknown`` (older comma three
logs, from before that field was filled in) still uses 2648 px at
1928x1208. If the size is not one of those three, the fallback is 2648 px
times ``width / 1928``, and the script says so.

The four pinned segments used by default are all 1928x1208, so they take
the 2648 px model. Mount roll/pitch/yaw is ``localizer.safetensors`` ``rpy``
when that vector is present; it is an extrinsic, not a focal length.

CSV columns
-----------
Written with ``scripts/yaw_table.py`` (the same writer and column order as
``inspect_comma5k.py``) to ``output/tables/<segment_id>_classical_yaw.csv``.

segment_id
    Hex id of the comma5k segment.
frame_index
    Zero-based ``fcamera.hevc`` frame at the center of the four-frame
    window the rate was measured on. One row is written for every camera
    frame. Frames at the ends of the segment, and frames where tracking or
    RANSAC failed, leave ``yaw_rate_est`` empty.
timestamp_s
    That frame's time in seconds on the localizer clock
    (``frame_info`` ``fcamera/t``, the same clock as ``localizer`` ``t``).
    Nine decimal places.
yaw_rate_est
    Yaw rate in rad/s, positive for a right turn. Empty when the estimate
    failed. This is the median-filtered window rate, not a metric speed.
yaw_rate_gt
    Ground-truth yaw rate in rad/s at ``timestamp_s``. Empty below 1 m/s
    horizontal speed.
speed_est
    Empty. Metric speed is estimated by ``classical_speed.py``, which
    writes the same columns. This script leaves the cell blank.
speed_gt
    Empty here. Ground-truth speed is the ECEF velocity magnitude.

Setup and run
-------------
    python -m venv .venv
    source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
    pip install -r requirements.txt

ffmpeg is required to decode HEVC. If ``ffmpeg`` is not on ``PATH``:

    # Ubuntu/Debian
    sudo apt-get install -y ffmpeg
    # macOS
    brew install ffmpeg

From the repository root:

    python scripts/classical_yaw.py

That is the same 4 pinned segments as ``inspect_comma5k.py``. ``--count 3``
or ``--count 5`` stays inside the 3-5 segment limit. Video is written under
``data/comma5k/`` and is gitignored. Each segment prints its mean absolute
yaw-rate error. A plot of the estimate against the ground truth is written
to ``output/plots/<segment_id>_classical_yaw.png`` and, because those plots
are small, also to ``results/plots/``. A one-page numeric summary is written
to ``results/classical_yaw_summary.json``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from collections import deque
from pathlib import Path

import numpy as np

from inspect_comma5k import (
    DEFAULT_SEGMENT_IDS,
    MIN_HORIZONTAL_SPEED_MPS,
    REPO_ID,
    decompress_rlog,
    ground_truth_series,
    load_event_schema,
)
from yaw_table import write_yaw_csv

# Openpilot CameraConfig focal lengths for the narrow road camera.
# Not stored in the segment; selected from the recorded width and height.
NARROW_FOCAL_PX = {
    (1928, 1208): 2648.0,
    (1344, 760): 1522.0 * 3.0 / 4.0,
    (1164, 874): 910.0,
}
FALLBACK_FOCAL_PX = 2648.0
FALLBACK_WIDTH = 1928
DEVICE_TYPE_NAMES = {
    0: "unknown",
    1: "neo",
    2: "chffrAndroid",
    3: "chffrIos",
    4: "tici",
    5: "pc",
    6: "tizi",
    7: "mici",
}

# device x-forward, y-right, z-down. view x-right, y-down, z-forward.
DEVICE_FROM_VIEW = np.array([
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
], dtype=np.float64)
VIEW_FROM_DEVICE = DEVICE_FROM_VIEW.T

BASELINE_FRAMES = 4
MEDIAN_WINDOW = 5
MAX_YAW_RATE_RAD_S = 1.5
MIN_TRACKS = 40
MIN_INLIERS = 30
RANSAC_THRESHOLD_PX = 1.0
FORWARD_BACKWARD_PX = 1.0
SKY_FRACTION = 0.05
HOOD_FRACTION = 0.20
NEEDED_FILES = ("fcamera.hevc", "rlog.zst", "localizer.safetensors", "frame_info.safetensors")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=4, choices=(3, 4, 5), help="how many of the pinned segments to run (default 4)")
    parser.add_argument("--segment-id", action="append", dest="segment_ids", help="run these ids instead (pass 3 to 5 times)")
    parser.add_argument("--data-dir", type=Path, default=Path("data/comma5k"))
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"), help="small summary and plots kept for the writeup")
    args = parser.parse_args()

    if args.segment_ids:
        segment_ids = args.segment_ids
        if not 3 <= len(segment_ids) <= 5:
            parser.error("pass 3 to 5 --segment-id values; this script does not download the full dataset")
    else:
        segment_ids = list(DEFAULT_SEGMENT_IDS[: args.count])

    check_yaw_sign()
    if shutil.which("ffmpeg") is None:
        print("ffmpeg is required to decode fcamera.hevc.")
        print("  Ubuntu/Debian: sudo apt-get install -y ffmpeg")
        print("  macOS:         brew install ffmpeg")
        return 1

    plot_dir = args.output_dir / "plots"
    table_dir = args.output_dir / "tables"
    plot_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    print(f"Classical yaw on {len(segment_ids)} segment(s) from {REPO_ID}.")
    print("Method: KLT + RANSAC essential matrix on fcamera.hevc. No metric speed, no VGGT.")
    print(f"Data directory: {args.data_dir.resolve()}")

    summaries = []
    for segment_id in segment_ids:
        summaries.append(run_segment(segment_id, args.data_dir, table_dir, plot_dir, args.results_dir / "plots"))
    write_summary(args.results_dir / "classical_yaw_summary.json", summaries)
    print(f"\nSummary: {(args.results_dir / 'classical_yaw_summary.json').resolve()}")
    return 0 if any(item.get("mae_rad_s") is not None for item in summaries) else 1


def run_segment(segment_id: str, data_dir: Path, table_dir: Path, plot_dir: Path, results_plot_dir: Path) -> dict:
    print(f"\n======== segment {segment_id} ========")
    paths = download_needed(segment_id, data_dir)
    summary = {"segment_id": segment_id, "mae_rad_s": None}
    if paths.get("fcamera.hevc") is None or paths.get("localizer.safetensors") is None or paths.get("frame_info.safetensors") is None:
        print("  missing fcamera, localizer, or frame_info; skipping")
        summary["error"] = "missing files"
        return summary

    from safetensors.numpy import load_file

    frame_info = load_file(str(paths["frame_info.safetensors"]))
    localizer = load_file(str(paths["localizer.safetensors"]))
    width = int(np.asarray(frame_info["fcamera/width"]).reshape(-1)[0])
    height = int(np.asarray(frame_info["fcamera/height"]).reshape(-1)[0])
    frame_t = np.asarray(frame_info["fcamera/t"], dtype=np.float64)
    device_type = int(np.asarray(frame_info["device_type"]).reshape(-1)[0]) if "device_type" in frame_info else None
    sensor = read_sensor(paths.get("rlog.zst"))
    intrinsics = camera_matrix(width, height)
    rpy = np.asarray(localizer["rpy"], dtype=np.float64) if "rpy" in localizer else np.zeros(3)
    print(
        f"  camera {width}x{height} device={DEVICE_TYPE_NAMES.get(device_type, device_type)} sensor={sensor or 'unread'}"
    )
    print(f"  intrinsics: {intrinsics['note']}")
    print(f"  tracking at {intrinsics['track_width']}x{intrinsics['track_height']}, focal {intrinsics['track_focal_px']:.1f} px")
    if "rpy" in localizer:
        print(f"  using localizer rpy rad: roll {rpy[0]:.4f} pitch {rpy[1]:.4f} yaw {rpy[2]:.4f}")
    else:
        print("  localizer has no rpy; treating the camera down-axis as vertical")

    series = ground_truth_series(localizer)
    if series is None:
        summary["error"] = "no ground truth"
        return summary
    yaw_gt = sample_yaw_gt(frame_t, np.asarray(series["t_abs"], dtype=np.float64), np.asarray(series["yaw_rate"], dtype=np.float64))
    yaw_est = estimate_yaw_rates(paths["fcamera.hevc"], frame_t, intrinsics, rpy)

    table_path = write_yaw_csv(table_dir / f"{segment_id}_classical_yaw.csv", rows_for(segment_id, frame_t, yaw_est, yaw_gt))
    compared = np.isfinite(yaw_est) & np.isfinite(yaw_gt)
    mae = float(np.mean(np.abs(yaw_est[compared] - yaw_gt[compared]))) if compared.any() else float("nan")
    gt_abs = float(np.mean(np.abs(yaw_gt[compared]))) if compared.any() else float("nan")
    print(f"  yaw table: {table_path}")
    print(
        f"  mean absolute error {mae:.4f} rad/s ({np.degrees(mae):.2f} deg/s)"
        f" over {int(compared.sum())} / {frame_t.shape[0]} frames"
    )
    print(f"  ground-truth mean absolute on those frames: {gt_abs:.4f} rad/s ({np.degrees(gt_abs):.2f} deg/s)")
    print(f"  estimates filled {int(np.isfinite(yaw_est).sum())} frames; ground truth hidden below {MIN_HORIZONTAL_SPEED_MPS:.0f} m/s")

    plot_path = plot_estimate(segment_id, frame_t, yaw_est, yaw_gt, mae, plot_dir)
    if plot_path is not None:
        results_plot_dir.mkdir(parents=True, exist_ok=True)
        kept = results_plot_dir / plot_path.name
        kept.write_bytes(plot_path.read_bytes())
        print(f"  plot: {plot_path}")

    summary.update({
        "mae_rad_s": None if not np.isfinite(mae) else round(mae, 6),
        "mae_deg_s": None if not np.isfinite(mae) else round(float(np.degrees(mae)), 4),
        "gt_mean_abs_rad_s": None if not np.isfinite(gt_abs) else round(gt_abs, 6),
        "frames": int(frame_t.shape[0]),
        "estimates": int(np.isfinite(yaw_est).sum()),
        "compared": int(compared.sum()),
        "device_type": DEVICE_TYPE_NAMES.get(device_type, device_type),
        "sensor": sensor,
        "width": width,
        "height": height,
        "focal_px": intrinsics["focal_px"],
        "focal_source": intrinsics["source"],
        "track_width": intrinsics["track_width"],
        "track_height": intrinsics["track_height"],
        "baseline_frames": BASELINE_FRAMES,
    })
    return summary


def download_needed(segment_id: str, data_dir: Path) -> dict[str, Path | None]:
    from huggingface_hub import hf_hub_download

    paths: dict[str, Path | None] = {}
    for name in NEEDED_FILES:
        repo_path = f"data/{segment_id}/{name}"
        print(f"  fetch {repo_path}")
        try:
            local = hf_hub_download(
                repo_id=REPO_ID,
                repo_type="dataset",
                filename=repo_path,
                local_dir=str(data_dir),
            )
        except Exception as exc:
            print(f"    FAILED: {type(exc).__name__}: {exc}")
            paths[name] = None
            continue
        path = Path(local)
        paths[name] = path
        print(f"    {path} ({path.stat().st_size / 1e6:.2f} MB)")
    return paths


def read_sensor(rlog_path: Path | None) -> str | None:
    """Sensor name from the first narrow-road frame. None if the rlog cannot be read."""
    if rlog_path is None:
        return None
    try:
        payload = decompress_rlog(rlog_path)
        events = load_event_schema().Event.read_multiple_bytes(payload)
        for event in events:
            if event.which() == "narrowRoadCameraState":
                return str(event.narrowRoadCameraState.sensor)
    except Exception as exc:
        print(f"  could not read the sensor from {rlog_path.name}: {type(exc).__name__}: {exc}")
    return None


def camera_matrix(width: int, height: int) -> dict:
    """Pinhole K at full resolution and at the half-resolution tracking image."""
    known = NARROW_FOCAL_PX.get((width, height))
    if known is None:
        focal = FALLBACK_FOCAL_PX * (width / FALLBACK_WIDTH)
        source = "fallback"
        note = (
            f"size {width}x{height} is not a published openpilot narrow camera; "
            f"assuming focal length {focal:.1f} px ({FALLBACK_FOCAL_PX:.0f} scaled by width/{FALLBACK_WIDTH}), "
            "principal point at the image center"
        )
    else:
        focal = known
        source = "openpilot-camera.py"
        note = (
            f"no K in the segment files; using the openpilot pinhole for {width}x{height}: "
            f"focal length {focal:.1f} px, principal point at the image center, no distortion"
        )
    track_width = width // 2
    track_height = height // 2
    if track_width % 2 or track_height % 2:
        track_width -= track_width % 2
        track_height -= track_height % 2
    scale_x = track_width / width
    scale_y = track_height / height
    full_k = np.array([
        [focal, 0.0, width / 2.0],
        [0.0, focal, height / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    track_k = np.array([
        [focal * scale_x, 0.0, (width / 2.0) * scale_x],
        [0.0, focal * scale_y, (height / 2.0) * scale_y],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    return {
        "focal_px": float(focal),
        "source": source,
        "note": note,
        "full_k": full_k,
        "track_k": track_k,
        "track_width": int(track_width),
        "track_height": int(track_height),
        "track_focal_px": float(focal * scale_x),
    }


def sample_yaw_gt(frame_t: np.ndarray, gt_t: np.ndarray, gt_yaw: np.ndarray) -> np.ndarray:
    """Linear interpolation. A frame whose neighbors are not both finite stays empty."""
    sampled = np.full(frame_t.shape[0], np.nan)
    if gt_t.shape[0] < 2:
        return sampled
    index = np.searchsorted(gt_t, frame_t, side="right")
    for i, timestamp in enumerate(frame_t):
        slot = int(index[i])
        if slot <= 0 or slot >= gt_t.shape[0]:
            continue
        yaw0 = gt_yaw[slot - 1]
        yaw1 = gt_yaw[slot]
        if not (np.isfinite(yaw0) and np.isfinite(yaw1)):
            continue
        span = float(gt_t[slot] - gt_t[slot - 1])
        if span <= 0:
            continue
        alpha = float(timestamp - gt_t[slot - 1]) / span
        sampled[i] = (1.0 - alpha) * float(yaw0) + alpha * float(yaw1)
    return sampled


def lucas_kanade_params() -> dict:
    """Pyramidal Lucas-Kanade settings for the yaw and speed trackers."""
    import cv2

    return dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )


def estimate_yaw_rates(video: Path, frame_t: np.ndarray, intrinsics: dict, rpy: np.ndarray) -> np.ndarray:
    import cv2

    cv2.setRNGSeed(0)
    width = intrinsics["track_width"]
    height = intrinsics["track_height"]
    n_frames = frame_t.shape[0]
    window_rate = np.full(n_frames, np.nan)
    mask = feature_mask(height, width)
    lk = lucas_kanade_params()
    buffered: deque[np.ndarray] = deque(maxlen=BASELINE_FRAMES + 1)
    decoded = 0
    for image in iter_gray_frames(video, width, height):
        if decoded >= n_frames:
            break
        buffered.append(image)
        decoded += 1
        if len(buffered) < BASELINE_FRAMES + 1:
            continue
        start = decoded - 1 - BASELINE_FRAMES
        dt = float(frame_t[start + BASELINE_FRAMES] - frame_t[start])
        yaw = yaw_from_pair(buffered[0], buffered[-1], intrinsics["track_k"], dt, rpy, mask, lk)
        if yaw is not None:
            window_rate[start] = yaw
    if decoded != n_frames:
        print(f"  decoded {decoded} frames, frame_info lists {n_frames}")

    centered = np.full(n_frames, np.nan)
    half = BASELINE_FRAMES // 2
    for start, value in enumerate(window_rate):
        center = start + half
        if center < n_frames and np.isfinite(value):
            centered[center] = value
    return median_smooth(centered, MEDIAN_WINDOW)


def feature_mask(height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    top = int(height * SKY_FRACTION)
    bottom = int(height * (1.0 - HOOD_FRACTION))
    mask[top:bottom, :] = 255
    return mask


def yaw_from_pair(img0: np.ndarray, img1: np.ndarray, k: np.ndarray, dt: float, rpy: np.ndarray, mask: np.ndarray, lk: dict) -> float | None:
    return yaw_pair_tracks(img0, img1, k, dt, rpy, mask, lk)["yaw"]


def yaw_pair_tracks(img0: np.ndarray, img1: np.ndarray, k: np.ndarray, dt: float, rpy: np.ndarray, mask: np.ndarray, lk: dict) -> dict:
    """Same KLT and RANSAC steps as the yaw estimate, plus the tracks.

    ``yaw`` is what ``yaw_from_pair`` returns. ``corners`` and ``forward``
    are Nx2. ``fb_ok`` is the forward-backward mask. ``inlier`` is true for
    those tracks that ``findEssentialMat`` kept; it is copied before
    ``recoverPose``, which rewrites the mask it is given. OpenCV calls stay
    in the same order, with the same arguments, as the yaw estimate.
    """
    import cv2

    result = {
        "yaw": None,
        "corners": None,
        "forward": None,
        "fb_ok": None,
        "forward_ok": None,
        "inlier": None,
        "n_detected": 0,
        "n_tracks": 0,
        "n_inliers": 0,
        "n_pose_inliers": 0,
    }
    if not (0.02 <= dt <= 1.0):
        return result
    corners = cv2.goodFeaturesToTrack(
        img0, mask=mask, maxCorners=700, qualityLevel=0.01, minDistance=8, blockSize=7,
    )
    if corners is None or len(corners) < MIN_TRACKS:
        if corners is not None:
            result["corners"] = corners.reshape(-1, 2).copy()
            result["n_detected"] = int(len(corners))
        return result
    forward, status, _err = cv2.calcOpticalFlowPyrLK(img0, img1, corners, None, **lk)
    backward, status_back, _err_back = cv2.calcOpticalFlowPyrLK(img1, img0, forward, None, **lk)
    mismatch = np.linalg.norm(backward - corners, axis=2).reshape(-1)
    fb_ok = (status.reshape(-1) == 1) & (status_back.reshape(-1) == 1) & np.isfinite(mismatch) & (mismatch < FORWARD_BACKWARD_PX)
    pts0 = corners[fb_ok].reshape(-1, 2)
    pts1 = forward[fb_ok].reshape(-1, 2)
    result.update({
        "corners": corners.reshape(-1, 2).copy(),
        "forward": forward.reshape(-1, 2).copy(),
        "fb_ok": fb_ok.copy(),
        "forward_ok": (status.reshape(-1) == 1).copy(),
        "inlier": np.zeros(fb_ok.shape[0], dtype=bool),
        "n_detected": int(len(corners)),
        "n_tracks": int(fb_ok.sum()),
    })
    if pts0.shape[0] < MIN_TRACKS:
        return result
    essential, inliers = cv2.findEssentialMat(
        pts0, pts1, k, method=cv2.RANSAC, prob=0.999, threshold=RANSAC_THRESHOLD_PX,
    )
    if essential is None or essential.shape[0] < 3:
        return result
    if inliers is not None:
        ransac = np.asarray(inliers).reshape(-1) > 0
        if ransac.shape[0] == pts0.shape[0]:
            result["inlier"][np.flatnonzero(fb_ok)] = ransac
            result["n_inliers"] = int(ransac.sum())
    _count, rotation, _translation, _pose_mask = cv2.recoverPose(essential[:3], pts0, pts1, k, mask=inliers)
    result["n_pose_inliers"] = int(_count)
    if int(_count) < MIN_INLIERS:
        return result
    yaw = yaw_rate_from_rotation(rotation, dt, rpy)
    if yaw is None or abs(yaw) > MAX_YAW_RATE_RAD_S:
        return result
    result["yaw"] = float(yaw)
    return result


def rot_from_euler(rpy: np.ndarray) -> np.ndarray:
    """Openpilot roll-pitch-yaw matrix. Zero angles are the identity."""
    roll, pitch, yaw = (float(rpy[0]), float(rpy[1]), float(rpy[2]))
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([
        [cp * cy, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [cp * sy, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=np.float64)


def yaw_rate_from_rotation(rotation: np.ndarray, dt: float, rpy: np.ndarray) -> float | None:
    """Vehicle yaw rate from the essential-matrix rotation.

    ``rotation`` maps points from the first camera to the second
    (``X2 = R X1``), which is the inverse of the camera's own motion.
    A positive result is a right turn about the calibrated down axis,
    matching ``atan2(v_east, v_north)`` increasing as the heading swings
    clockwise when viewed from above.
    """
    import cv2

    rvec, _jacobian = cv2.Rodrigues(np.asarray(rotation, dtype=np.float64))
    omega_view = -rvec.reshape(3) / dt
    omega_device = DEVICE_FROM_VIEW @ omega_view
    omega_calib = rot_from_euler(rpy).T @ omega_device
    yaw = float(omega_calib[2])
    if not np.isfinite(yaw):
        return None
    return yaw


def median_smooth(values: np.ndarray, window: int) -> np.ndarray:
    """Offline median. A sample with fewer than three finite neighbors is kept raw."""
    if window <= 1:
        return values.copy()
    half = window // 2
    smoothed = np.full(values.shape, np.nan)
    for i in range(values.shape[0]):
        chunk = values[max(0, i - half): i + half + 1]
        finite = chunk[np.isfinite(chunk)]
        if finite.size >= 3:
            smoothed[i] = float(np.median(finite))
        elif np.isfinite(values[i]):
            smoothed[i] = float(values[i])
    return smoothed


def iter_gray_frames(video: Path, width: int, height: int):
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-probesize", "5000000", "-analyzeduration", "5000000",
        "-f", "hevc", "-i", str(video),
        "-vf", f"scale={width}:{height}:flags=area",
        "-pix_fmt", "gray", "-fps_mode", "passthrough",
        "-f", "rawvideo", "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None
    frame_bytes = width * height
    try:
        while True:
            raw = read_exact(proc.stdout, frame_bytes)
            if raw is None:
                break
            yield np.frombuffer(raw, dtype=np.uint8).reshape(height, width).copy()
    finally:
        proc.stdout.close()
        code = proc.wait(timeout=60)
        if code != 0:
            print(f"  ffmpeg exited {code} while decoding {video.name}")


def read_exact(stream, count: int) -> bytes | None:
    chunks = []
    got = 0
    while got < count:
        chunk = stream.read(count - got)
        if not chunk:
            return None
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def rows_for(segment_id: str, frame_t: np.ndarray, yaw_est: np.ndarray, yaw_gt: np.ndarray) -> list[dict]:
    rows = []
    for index, (timestamp, estimate, truth) in enumerate(zip(frame_t, yaw_est, yaw_gt)):
        rows.append({
            "segment_id": segment_id,
            "frame_index": index,
            "timestamp_s": float(timestamp),
            "yaw_rate_est": float(estimate),
            "yaw_rate_gt": float(truth),
        })
    return rows


def plot_estimate(segment_id: str, frame_t: np.ndarray, yaw_est: np.ndarray, yaw_gt: np.ndarray, mae: float, plot_dir: Path) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"  plot failed: {type(exc).__name__}: {exc}")
        return None
    time_s = frame_t - frame_t[0]
    figure, axis = plt.subplots(figsize=(10, 4), constrained_layout=True)
    axis.plot(time_s, yaw_gt, color="#b85c38", linewidth=1.0, label="ground truth")
    axis.plot(time_s, yaw_est, color="#1f4e79", linewidth=1.0, label="KLT + essential")
    axis.set_xlabel("time from segment start (s)")
    axis.set_ylabel("yaw rate (rad/s)")
    axis.grid(True, alpha=0.3)
    axis.legend(loc="upper right")
    mae_text = f"{mae:.4f} rad/s" if np.isfinite(mae) else "n/a"
    axis.set_title(f"{segment_id} yaw rate, mean absolute error {mae_text}")
    plot_path = plot_dir / f"{segment_id}_classical_yaw.png"
    figure.savefig(plot_path, dpi=100)
    plt.close(figure)
    return plot_path


def write_summary(path: Path, summaries: list[dict]) -> None:
    payload = {
        "method": "KLT + RANSAC essential matrix on fcamera.hevc",
        "baseline_frames": BASELINE_FRAMES,
        "median_window": MEDIAN_WINDOW,
        "positive_yaw": "right turn, matching inspect_comma5k course rate",
        "intrinsics": (
            "No camera matrix is stored in frame_info, the localizer, or the rlog. "
            "Focal length is the openpilot pinhole value for the recorded size "
            "(2648 px at 1928x1208), principal point at the image center."
        ),
        "segments": summaries,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def check_yaw_sign() -> None:
    """A pure right turn about the device down-axis must come out positive."""
    psi = 0.02
    dt = 0.2
    cosine, sine = np.cos(psi), np.sin(psi)
    body = np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])
    rotation = VIEW_FROM_DEVICE @ body.T @ DEVICE_FROM_VIEW
    yaw = yaw_rate_from_rotation(rotation, dt, np.zeros(3))
    if yaw is None or abs(yaw - psi / dt) > 1e-6:
        raise RuntimeError(f"yaw sign check failed: got {yaw}, expected {psi / dt}")


if __name__ == "__main__":
    sys.exit(main())
