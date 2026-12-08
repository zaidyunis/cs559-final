#!/usr/bin/env python3
"""Estimate metric speed from the comma5k narrow road camera.

Method
------
Yaw rate is scale-free and already comes from ``classical_yaw.py``. This
script does not replace that estimate. Speed needs a metric scale, which
this script takes from the ground plane and a known camera height. There
is no trained model and no VGGT.

Speed is measured between consecutive frames, not across the yaw script's
four-frame baseline. At highway speed a road point 8 m ahead moves about
100 px in 0.2 s, and Lucas-Kanade keeps the tracks that barely moved, so a
four-frame essential-matrix translation comes out far too small. One frame
(about 0.05 s) stays inside the tracker. The essential matrix is still
fit, on features across the whole frame so the road plane does not make it
degenerate, and only its yaw is used: that angle is a few milliradians and
it takes the rotational part out of the ground points. The unit translation
from ``recoverPose`` is discarded. It has no metric scale.

Road corners, plus the brightest road pixels (lane paint), in the band
6 m to 20 m ahead are tracked and back-projected onto the ground plane. The plane is z = 0 in the calibrated
frame (x forward, y right, z down). The camera sits
``CAMERA_HEIGHT_M`` meters above the calib origin, along the view-frame
down axis. That is the extrinsic openpilot builds in
``get_view_frame_from_calib_frame`` (``common/transformations/camera.py``).
Mount roll/pitch/yaw is ``localizer.safetensors`` ``rpy`` when that vector
is present, the same extrinsic the yaw script uses for the down axis.

Tracks have to move away from the vanishing point of the calibrated forward
axis. Asphalt corners that stick in place fail that test. The speed is the
flow-weighted median of the remaining points' forward displacement, divided
by the timestamp step. A 5-frame median drops isolated spikes. The result
is a magnitude, comparable to the ground-truth speed.

Camera height
-------------
comma5k does not store a per-segment camera height. Openpilot's calibrator
(``selfdrive/locationd/calibrationd.py``, ``HEIGHT_INIT``) uses 1.22 m as
the road-camera height for the comma three / 3X (device types tici and
tizi) until a per-car height is learned. The pinned segments are tici and
tizi, so this script uses that prior: **1.22 m**. Speed scales linearly
with the assumed height. A taller vehicle will read high by the same
factor. The focal length does not set the scale. Intrinsics are the yaw
script's openpilot pinhole (2648 px at 1928x1208, principal point at the
center), scaled to the half-resolution tracking image.

Ground truth
------------
``inspect_comma5k.ground_truth_series`` speed: the magnitude of the ECEF
velocity ``states[:, 7:10]``, interpolated to ``fcamera`` timestamps.
Samples are kept at every speed, including stopped. The yaw-rate mask
below 1 m/s does not apply to speed.

CSV columns
-----------
Written with ``scripts/yaw_table.py`` (the same writer and column order as
the yaw and inspect scripts) to
``output/tables/<segment_id>_classical_speed.csv``. ``yaw_rate_est`` and
``yaw_rate_gt`` are left empty. ``speed_est`` and ``speed_gt`` are meters
per second.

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

    python scripts/classical_speed.py

That is the same 4 pinned segments as ``classical_yaw.py`` and
``inspect_comma5k.py``. ``--count 3`` or ``--count 5`` stays inside the
3-5 segment limit. Video is written under ``data/comma5k/`` and is
gitignored. Each segment prints its mean absolute speed error in m/s. A
plot of the estimate against the ground truth is written to
``output/plots/<segment_id>_classical_speed.png`` and, because those plots
are small, also to ``results/plots/``. A one-page numeric summary is
written to ``results/classical_speed_summary.json``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from classical_yaw import (
    DEVICE_FROM_VIEW,
    DEVICE_TYPE_NAMES,
    FORWARD_BACKWARD_PX,
    MAX_YAW_RATE_RAD_S,
    MEDIAN_WINDOW,
    MIN_INLIERS,
    MIN_TRACKS,
    RANSAC_THRESHOLD_PX,
    VIEW_FROM_DEVICE,
    camera_matrix,
    download_needed,
    feature_mask,
    iter_gray_frames,
    lucas_kanade_params,
    median_smooth,
    rot_from_euler,
    sample_yaw_gt as sample_at_frames,
    yaw_rate_from_rotation,
)
from inspect_comma5k import (
    DEFAULT_SEGMENT_IDS,
    REPO_ID,
    ground_truth_series,
)
from yaw_table import write_yaw_csv

# openpilot selfdrive/locationd/calibrationd.py HEIGHT_INIT.
# Road-camera height above the ground for comma three / 3X (tici, tizi).
# Not a per-segment measurement. Speed scales linearly with this value.
CAMERA_HEIGHT_M = 1.22

MIN_FORWARD_M = 6.0
MAX_FORWARD_M = 20.0
MAX_LATERAL_M = 4.0
MIN_GROUND_TRACKS = 12
MIN_ALIGNED_TRACKS = 8
MAX_SPEED_MPS = 50.0
MAX_FLOW_PX = 140.0
ALIGN_MIN_COSINE = 0.75
MIN_FLOW_PX = 1.0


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

    check_speed_geometry()
    if shutil.which("ffmpeg") is None:
        print("ffmpeg is required to decode fcamera.hevc.")
        print("  Ubuntu/Debian: sudo apt-get install -y ffmpeg")
        print("  macOS:         brew install ffmpeg")
        return 1

    plot_dir = args.output_dir / "plots"
    table_dir = args.output_dir / "tables"
    plot_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    print(f"Metric speed on {len(segment_ids)} segment(s) from {REPO_ID}.")
    print(f"Method: ground plane at camera height {CAMERA_HEIGHT_M:.2f} m. Consecutive-frame KLT, essential-matrix yaw. No VGGT.")
    print(f"Data directory: {args.data_dir.resolve()}")

    summaries = []
    for segment_id in segment_ids:
        summaries.append(run_segment(segment_id, args.data_dir, table_dir, plot_dir, args.results_dir / "plots"))
    write_summary(args.results_dir / "classical_speed_summary.json", summaries)
    print(f"\nSummary: {(args.results_dir / 'classical_speed_summary.json').resolve()}")
    return 0 if any(item.get("mae_m_s") is not None for item in summaries) else 1


def run_segment(segment_id: str, data_dir: Path, table_dir: Path, plot_dir: Path, results_plot_dir: Path) -> dict:
    print(f"\n======== segment {segment_id} ========")
    paths = download_needed(segment_id, data_dir)
    summary = {"segment_id": segment_id, "mae_m_s": None, "camera_height_m": CAMERA_HEIGHT_M}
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
    intrinsics = camera_matrix(width, height)
    rpy = np.asarray(localizer["rpy"], dtype=np.float64).reshape(-1) if "rpy" in localizer else np.zeros(3)
    if rpy.shape[0] != 3:
        print(f"  localizer rpy has shape {rpy.shape}; treating the camera as aligned with the car")
        rpy = np.zeros(3)
    print(f"  camera {width}x{height} device={DEVICE_TYPE_NAMES.get(device_type, device_type)}")
    print(f"  intrinsics: {intrinsics['note']}")
    print(f"  camera height {CAMERA_HEIGHT_M:.2f} m (openpilot HEIGHT_INIT, not measured on this segment)")
    if "rpy" in localizer and np.asarray(localizer["rpy"]).size == 3:
        print(f"  using localizer rpy rad: roll {rpy[0]:.4f} pitch {rpy[1]:.4f} yaw {rpy[2]:.4f}")
    else:
        print("  localizer has no rpy; treating the road as perpendicular to the camera down-axis")

    series = ground_truth_series(localizer)
    if series is None:
        summary["error"] = "no ground truth"
        return summary
    speed_gt = sample_at_frames(
        frame_t,
        np.asarray(series["t_abs"], dtype=np.float64),
        np.asarray(series["speed"], dtype=np.float64),
    )
    speed_est, track_stats = estimate_speeds(paths["fcamera.hevc"], frame_t, intrinsics, rpy)

    table_path = write_yaw_csv(table_dir / f"{segment_id}_classical_speed.csv", rows_for(segment_id, frame_t, speed_est, speed_gt))
    compared = np.isfinite(speed_est) & np.isfinite(speed_gt)
    mae = float(np.mean(np.abs(speed_est[compared] - speed_gt[compared]))) if compared.any() else float("nan")
    median_ae = float(np.median(np.abs(speed_est[compared] - speed_gt[compared]))) if compared.any() else float("nan")
    mean_gt = float(np.mean(speed_gt[compared])) if compared.any() else float("nan")
    mean_est = float(np.mean(speed_est[compared])) if compared.any() else float("nan")
    print(f"  speed table: {table_path}")
    print(
        f"  mean absolute error {mae:.3f} m/s"
        f" over {int(compared.sum())} / {frame_t.shape[0]} frames"
    )
    print(f"  median absolute error {median_ae:.3f} m/s")
    print(f"  mean speed on those frames: estimate {mean_est:.3f} m/s, ground truth {mean_gt:.3f} m/s")
    if track_stats["ground_tracks"]:
        print(f"  median ground tracks per window: {int(np.median(track_stats['ground_tracks']))}")

    plot_path = plot_estimate(segment_id, frame_t, speed_est, speed_gt, mae, plot_dir)
    if plot_path is not None:
        results_plot_dir.mkdir(parents=True, exist_ok=True)
        kept = results_plot_dir / plot_path.name
        kept.write_bytes(plot_path.read_bytes())
        print(f"  plot: {plot_path}")

    summary.update({
        "mae_m_s": None if not np.isfinite(mae) else round(mae, 4),
        "median_abs_m_s": None if not np.isfinite(median_ae) else round(median_ae, 4),
        "mean_speed_est_m_s": None if not np.isfinite(mean_est) else round(mean_est, 4),
        "mean_speed_gt_m_s": None if not np.isfinite(mean_gt) else round(mean_gt, 4),
        "frames": int(frame_t.shape[0]),
        "estimates": int(np.isfinite(speed_est).sum()),
        "compared": int(compared.sum()),
        "device_type": DEVICE_TYPE_NAMES.get(device_type, device_type),
        "width": width,
        "height": height,
        "focal_px": intrinsics["focal_px"],
        "rpy_rad": [round(float(v), 6) for v in rpy],
        "baseline_frames": 1,
        "median_ground_tracks": None if not track_stats["ground_tracks"] else int(np.median(track_stats["ground_tracks"])),
    })
    return summary


def plane_extrinsic(rpy: np.ndarray, height: float) -> tuple[np.ndarray, np.ndarray]:
    """Openpilot ``get_view_frame_from_calib_frame`` without the homogeneous row.

    A calib-frame point (origin on the road, z down) maps to the view frame as
    ``R @ X + [0, height, 0]``. ``height`` is meters along view-down from the
    camera to the calib origin, which sits on the road.
    """
    rotation = VIEW_FROM_DEVICE @ rot_from_euler(rpy)
    translation = np.array([0.0, float(height), 0.0], dtype=np.float64)
    return rotation, translation


def backproject_ground(pixels: np.ndarray, k: np.ndarray, rpy: np.ndarray, height: float) -> np.ndarray:
    """Image points to metric view-frame points on the ground plane. Invalid rows are nan."""
    rotation, translation = plane_extrinsic(rpy, height)
    normal = rotation.T[2]
    rays = np.concatenate([pixels, np.ones((pixels.shape[0], 1))], axis=1) @ np.linalg.inv(k).T
    denom = rays @ normal
    numer = float(normal @ translation)
    lam = np.full(pixels.shape[0], np.nan, dtype=np.float64)
    good = np.abs(denom) > 1e-8
    lam[good] = numer / denom[good]
    points = lam[:, None] * rays
    points[~(good & (lam > 0.0))] = np.nan
    return points


def calib_from_view(points: np.ndarray, rpy: np.ndarray, height: float) -> np.ndarray:
    rotation, translation = plane_extrinsic(rpy, height)
    return (points - translation) @ rotation


def project_calib(points: np.ndarray, k: np.ndarray, rpy: np.ndarray, height: float) -> tuple[np.ndarray, np.ndarray]:
    rotation, translation = plane_extrinsic(rpy, height)
    view = points @ rotation.T + translation
    depth = view[:, 2].copy()
    pixels = (view @ k.T)[:, :2] / view[:, 2:3]
    pixels[depth <= 0.1] = np.nan
    return pixels, depth


def estimate_speeds(video: Path, frame_t: np.ndarray, intrinsics: dict, rpy: np.ndarray) -> tuple[np.ndarray, dict]:
    import cv2

    cv2.setRNGSeed(0)
    width = intrinsics["track_width"]
    height = intrinsics["track_height"]
    k = intrinsics["track_k"]
    n_frames = frame_t.shape[0]
    window_speed = np.full(n_frames, np.nan)
    broad = feature_mask(height, width)
    road = road_mask(width, height, k, rpy)
    vp = vanishing_point(k, rpy)
    print(
        f"  road mask {int((road > 0).sum())} px, vanishing point ({vp[0]:.0f}, {vp[1]:.0f}), "
        f"band {MIN_FORWARD_M:.0f}-{MAX_FORWARD_M:.0f} m, consecutive frames"
    )
    lk = lucas_kanade_params()
    stats = {"ground_tracks": []}
    previous = None
    previous_index = None
    decoded = 0
    for image in iter_gray_frames(video, width, height):
        if decoded >= n_frames:
            break
        if previous is not None and previous_index is not None:
            dt = float(frame_t[decoded] - frame_t[previous_index])
            if 0.02 <= dt <= 0.12:
                psi = yaw_angle(previous, image, k, broad, lk, dt, rpy)
                speed, used = speed_from_pair(previous, image, road, k, rpy, dt, vp, psi, lk)
                if speed is not None:
                    window_speed[previous_index] = speed
                    stats["ground_tracks"].append(used)
        previous = image
        previous_index = decoded
        decoded += 1
        if decoded % 400 == 0:
            print(f"  tracked {decoded} / {n_frames} frames")
    if decoded != n_frames:
        print(f"  decoded {decoded} frames, frame_info lists {n_frames}")
    return median_smooth(window_speed, MEDIAN_WINDOW), stats


def vanishing_point(k: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    """Image point where the calibrated forward axis meets the plane at infinity."""
    rotation, _translation = plane_extrinsic(rpy, CAMERA_HEIGHT_M)
    direction = rotation @ np.array([1.0, 0.0, 0.0])
    if direction[2] <= 1e-6:
        return np.array([k[0, 2], k[1, 2]], dtype=np.float64)
    pixels = k @ direction
    return pixels[:2] / pixels[2]


def road_mask(width: int, height: int, k: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    vs, us = np.mgrid[0:height, 0:width]
    pixels = np.stack([us.ravel(), vs.ravel()], axis=1).astype(np.float64)
    calib = calib_from_view(backproject_ground(pixels, k, rpy, CAMERA_HEIGHT_M), rpy, CAMERA_HEIGHT_M)
    ok = (
        np.isfinite(calib).all(axis=1)
        & (calib[:, 0] >= MIN_FORWARD_M)
        & (calib[:, 0] <= MAX_FORWARD_M)
        & (np.abs(calib[:, 1]) <= MAX_LATERAL_M)
    )
    mask = np.zeros(height * width, dtype=np.uint8)
    mask[ok] = 255
    return mask.reshape(height, width)


def essential_rotation(img0: np.ndarray, img1: np.ndarray, k: np.ndarray, mask: np.ndarray, lk: dict, dt: float, rpy: np.ndarray) -> np.ndarray | None:
    """Camera rotation over the baseline. None when the essential matrix is not usable.

    Features cover the whole frame except sky and hood, same as the yaw script,
    so the road plane does not make the five-point fit degenerate.
    """
    import cv2

    corners = cv2.goodFeaturesToTrack(
        img0, mask=mask, maxCorners=700, qualityLevel=0.01, minDistance=8, blockSize=7,
    )
    if corners is None or len(corners) < MIN_TRACKS:
        return None
    forward, status, _err = cv2.calcOpticalFlowPyrLK(img0, img1, corners, None, **lk)
    backward, status_back, _err_back = cv2.calcOpticalFlowPyrLK(img1, img0, forward, None, **lk)
    mismatch = np.linalg.norm(backward - corners, axis=2).reshape(-1)
    ok = (status.reshape(-1) == 1) & (status_back.reshape(-1) == 1) & np.isfinite(mismatch) & (mismatch < FORWARD_BACKWARD_PX)
    pts0 = corners[ok].reshape(-1, 2)
    pts1 = forward[ok].reshape(-1, 2)
    if pts0.shape[0] < MIN_TRACKS:
        return None
    essential, inliers = cv2.findEssentialMat(
        pts0, pts1, k, method=cv2.RANSAC, prob=0.999, threshold=RANSAC_THRESHOLD_PX,
    )
    if essential is None or essential.shape[0] < 3:
        return None
    count, rotation, _translation, _pose_mask = cv2.recoverPose(essential[:3], pts0, pts1, k, mask=inliers)
    if int(count) < MIN_INLIERS:
        return None
    rotation = np.asarray(rotation, dtype=np.float64)
    yaw = yaw_rate_from_rotation(rotation, dt, rpy)
    cosine = float(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))
    angle = float(np.arccos(cosine))
    if yaw is None or abs(yaw) > MAX_YAW_RATE_RAD_S or angle > MAX_YAW_RATE_RAD_S * dt * 2.0:
        return None
    return rotation


def road_points(img: np.ndarray, road: np.ndarray) -> np.ndarray | None:
    """Corners plus a stride of the brightest road pixels.

    Blank asphalt produces corners that stick in place. Lane paint is the
    bright structure that actually moves with the ground, and at highway
    speed it is what carries the scale.
    """
    points, _kinds = road_points_labeled(img, road)
    return points


def road_points_labeled(img: np.ndarray, road: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    """``road_points`` plus a kind per point: 0 corner, 1 lane paint.

    Corners come first, then the bright pixels, same as ``road_points``.
    """
    import cv2

    corners = cv2.goodFeaturesToTrack(
        img, mask=road, maxCorners=400, qualityLevel=0.01, minDistance=7, blockSize=7,
    )
    bright = None
    values = img[road > 0]
    if values.size:
        level = float(np.percentile(values, 90))
        ys, xs = np.where((road > 0) & (img >= level))
        if xs.size:
            step = max(1, int(xs.size // 350))
            bright = np.stack([xs[::step], ys[::step]], axis=1).astype(np.float32).reshape(-1, 1, 2)
    parts = []
    kinds = []
    if corners is not None and len(corners):
        parts.append(corners.astype(np.float32))
        kinds.append(np.zeros(len(corners), dtype=np.int8))
    if bright is not None and len(bright):
        parts.append(bright)
        kinds.append(np.ones(len(bright), dtype=np.int8))
    if not parts:
        return None, None
    return np.concatenate(parts, axis=0), np.concatenate(kinds, axis=0)


def yaw_angle(img0: np.ndarray, img1: np.ndarray, k: np.ndarray, mask: np.ndarray, lk: dict, dt: float, rpy: np.ndarray) -> float:
    """Yaw change in radians from the essential matrix. Zero when that fit is rejected."""
    rotation = essential_rotation(img0, img1, k, mask, lk, dt, rpy)
    if rotation is None:
        return 0.0
    yaw = yaw_rate_from_rotation(rotation, dt, rpy)
    if yaw is None:
        return 0.0
    return float(yaw) * float(dt)


def speed_from_pair(
    img0: np.ndarray,
    img1: np.ndarray,
    road: np.ndarray,
    k: np.ndarray,
    rpy: np.ndarray,
    dt: float,
    vp: np.ndarray,
    psi: float,
    lk: dict,
) -> tuple[float | None, int]:
    """Flow-weighted median forward speed of expansion-aligned road tracks."""
    detail = speed_pair_tracks(img0, img1, road, k, rpy, dt, vp, psi, lk)
    return detail["speed"], detail["used"]


def speed_pair_tracks(
    img0: np.ndarray,
    img1: np.ndarray,
    road: np.ndarray,
    k: np.ndarray,
    rpy: np.ndarray,
    dt: float,
    vp: np.ndarray,
    psi: float,
    lk: dict,
) -> dict:
    """Same road tracks ``speed_from_pair`` scores, with the kept mask.

    ``speed`` and ``used`` match that function. ``kinds`` is 0 for a corner
    and 1 for lane paint. ``tracked`` passed the forward-backward and max-flow
    checks. ``kept`` is the subset that enters the weighted median.
    """
    empty = {
        "speed": None,
        "used": 0,
        "points": None,
        "kinds": None,
        "forward": None,
        "tracked": None,
        "kept": None,
    }
    points, kinds = road_points_labeled(img0, road)
    if points is None or len(points) < MIN_ALIGNED_TRACKS:
        if points is not None:
            n = int(len(points))
            empty["points"] = points.reshape(-1, 2).copy()
            empty["kinds"] = kinds.copy()
            empty["forward"] = np.full((n, 2), np.nan)
            empty["tracked"] = np.zeros(n, dtype=bool)
            empty["kept"] = np.zeros(n, dtype=bool)
        return empty
    tracked, flow_pts = track_points_mask(img0, img1, points, lk)
    n = int(kinds.shape[0])
    forward = np.full((n, 2), np.nan)
    if int(tracked.sum()) > 0:
        forward[tracked] = flow_pts[tracked].reshape(-1, 2)
    kept = np.zeros(n, dtype=bool)
    detail = {
        "speed": None,
        "used": 0,
        "points": points.reshape(-1, 2).copy(),
        "kinds": kinds.copy(),
        "forward": forward,
        "tracked": tracked.copy(),
        "kept": kept,
    }
    if int(tracked.sum()) < MIN_ALIGNED_TRACKS:
        return detail
    pts0 = points[tracked].reshape(-1, 2)
    pts1 = flow_pts[tracked].reshape(-1, 2)
    flow = pts1 - pts0
    magnitude = np.linalg.norm(flow, axis=1)
    away = pts0 - vp.reshape(1, 2)
    align = np.sum(flow * away, axis=1) / (magnitude * np.linalg.norm(away, axis=1) + 1e-9)
    ground0 = calib_from_view(backproject_ground(pts0, k, rpy, CAMERA_HEIGHT_M), rpy, CAMERA_HEIGHT_M)
    ground1 = calib_from_view(backproject_ground(pts1, k, rpy, CAMERA_HEIGHT_M), rpy, CAMERA_HEIGHT_M)
    # Undo the yaw about the calib down-axis. psi is the right-turn angle.
    cosine, sine = np.cos(psi), np.sin(psi)
    ahead = ground0[:, 0] - (cosine * ground1[:, 0] - sine * ground1[:, 1])
    forward_m = ahead / dt
    ok = (
        np.isfinite(forward_m)
        & np.isfinite(ground0).all(axis=1)
        & (ground0[:, 0] >= MIN_FORWARD_M)
        & (ground0[:, 0] <= MAX_FORWARD_M)
        & (np.abs(ground0[:, 1]) <= MAX_LATERAL_M)
        & (align >= ALIGN_MIN_COSINE)
        & (magnitude >= MIN_FLOW_PX)
        & (forward_m > 0.0)
        & (forward_m < MAX_SPEED_MPS)
    )
    used = int(ok.sum())
    detail["used"] = used
    if used < MIN_ALIGNED_TRACKS:
        return detail
    speed = weighted_median(forward_m[ok], magnitude[ok])
    if not np.isfinite(speed) or speed > MAX_SPEED_MPS or speed < 0.0:
        return detail
    detail["kept"][np.flatnonzero(tracked)[ok]] = True
    detail["speed"] = float(speed)
    return detail


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    ordered = values[order]
    cumulative = np.cumsum(weights[order])
    index = int(np.searchsorted(cumulative, 0.5 * float(cumulative[-1])))
    return float(ordered[min(index, ordered.shape[0] - 1)])


def track_points(img0: np.ndarray, img1: np.ndarray, points: np.ndarray, lk: dict) -> tuple[np.ndarray | None, np.ndarray | None]:
    ok, forward = track_points_mask(img0, img1, points, lk)
    if int(ok.sum()) == 0:
        return None, None
    return points[ok].reshape(-1, 2), forward[ok].reshape(-1, 2)


def track_points_mask(img0: np.ndarray, img1: np.ndarray, points: np.ndarray, lk: dict) -> tuple[np.ndarray, np.ndarray]:
    """Forward-backward mask from ``track_points``, and the forward points."""
    import cv2

    forward, status, _err = cv2.calcOpticalFlowPyrLK(img0, img1, points, None, **lk)
    backward, status_back, _err_back = cv2.calcOpticalFlowPyrLK(img1, img0, forward, None, **lk)
    mismatch = np.linalg.norm(backward - points, axis=2).reshape(-1)
    flow = np.linalg.norm(forward - points, axis=2).reshape(-1)
    ok = (
        (status.reshape(-1) == 1)
        & (status_back.reshape(-1) == 1)
        & np.isfinite(mismatch)
        & (mismatch < FORWARD_BACKWARD_PX)
        & np.isfinite(flow)
        & (flow < MAX_FLOW_PX)
    )
    return ok, forward


def camera_translations(point_motion: np.ndarray, rotation: np.ndarray, rpy: np.ndarray) -> np.ndarray:
    """Camera displacement in the calib frame, one row per ground point.

    ``point_motion`` is ``X1 - R X0`` in the view frame, the rigid motion of a
    static point. The camera center moved by ``-R.T @ t`` in the first view.
    """
    view = -(rotation.T @ point_motion.T).T
    device = (DEVICE_FROM_VIEW @ view.T).T
    return (rot_from_euler(rpy).T @ device.T).T


def robust_speed(point_motion: np.ndarray, rotation: np.ndarray, rpy: np.ndarray, dt: float) -> tuple[float | None, int]:
    translations = camera_translations(point_motion, rotation, rpy)
    finite = np.isfinite(translations).all(axis=1)
    translations = translations[finite]
    if translations.shape[0] < MIN_GROUND_TRACKS:
        return None, int(translations.shape[0])
    med = np.median(translations[:, :2], axis=0)
    deviation = np.hypot(translations[:, 0] - med[0], translations[:, 1] - med[1])
    mad = float(np.median(deviation))
    if mad > 1.5:
        return None, int(translations.shape[0])
    keep = deviation <= max(0.35, 3.0 * 1.4826 * mad)
    if int(keep.sum()) < MIN_GROUND_TRACKS:
        return None, int(keep.sum())
    med = np.median(translations[keep][:, :2], axis=0)
    speed = speed_from_horizontal(float(med[0]), float(med[1]), dt)
    if speed is None:
        return None, int(keep.sum())
    return speed, int(keep.sum())


def speed_from_horizontal(forward_m: float, lateral_m: float, dt: float) -> float | None:
    horizontal = float(np.hypot(forward_m, lateral_m))
    if not np.isfinite(horizontal) or dt <= 0.0:
        return None
    if forward_m < 0.0 and horizontal > 0.15:
        return None
    speed = horizontal / float(dt)
    if not np.isfinite(speed) or speed > MAX_SPEED_MPS:
        return None
    return speed


def rows_for(segment_id: str, frame_t: np.ndarray, speed_est: np.ndarray, speed_gt: np.ndarray) -> list[dict]:
    rows = []
    for index, (timestamp, estimate, truth) in enumerate(zip(frame_t, speed_est, speed_gt)):
        rows.append({
            "segment_id": segment_id,
            "frame_index": index,
            "timestamp_s": float(timestamp),
            "yaw_rate_est": "",
            "yaw_rate_gt": "",
            "speed_est": float(estimate),
            "speed_gt": float(truth),
        })
    return rows


def plot_estimate(segment_id: str, frame_t: np.ndarray, speed_est: np.ndarray, speed_gt: np.ndarray, mae: float, plot_dir: Path) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"  plot failed: {type(exc).__name__}: {exc}")
        return None
    time_s = frame_t - frame_t[0]
    figure, axis = plt.subplots(figsize=(10, 4), constrained_layout=True)
    axis.plot(time_s, speed_gt, color="#b85c38", linewidth=1.0, label="ground truth")
    axis.plot(time_s, speed_est, color="#1f4e79", linewidth=1.0, label="ground plane")
    axis.set_xlabel("time from segment start (s)")
    axis.set_ylabel("speed (m/s)")
    axis.grid(True, alpha=0.3)
    axis.legend(loc="upper right")
    mae_text = f"{mae:.2f} m/s" if np.isfinite(mae) else "n/a"
    axis.set_title(f"{segment_id} speed, height {CAMERA_HEIGHT_M:.2f} m, mean absolute error {mae_text}")
    plot_path = plot_dir / f"{segment_id}_classical_speed.png"
    figure.savefig(plot_path, dpi=100)
    plt.close(figure)
    return plot_path


def write_summary(path: Path, summaries: list[dict]) -> None:
    payload = {
        "method": (
            "ground-plane metric scale from a known camera height; "
            "consecutive-frame KLT on the road, essential-matrix yaw removed, "
            "flow-weighted median of expansion-aligned tracks"
        ),
        "camera_height_m": CAMERA_HEIGHT_M,
        "camera_height_source": (
            "openpilot selfdrive/locationd/calibrationd.py HEIGHT_INIT = 1.22 m, "
            "the comma three / 3X road-camera prior. comma5k does not store a per-segment height. "
            "Speed scales linearly with this assumption."
        ),
        "baseline_frames": 1,
        "median_window": MEDIAN_WINDOW,
        "ground_truth": "magnitude of localizer ECEF velocity states[:, 7:10]",
        "segments": summaries,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def check_speed_geometry() -> None:
    """A known rig motion on a flat road must come back as that speed.

    The recoverPose case uses the same essential-matrix call as the video
    path, so a flipped rotation or a height applied on the wrong axis fails
    here before any segment is downloaded.
    """
    import cv2

    cv2.setRNGSeed(0)
    scenarios = (
        (np.zeros(3), 0.0, np.array([4.0, 0.0, 0.0])),
        (np.array([0.01, 0.08, -0.02]), 0.03, np.array([4.0, 0.2, 0.0])),
    )
    k = np.array([[1324.0, 0.0, 482.0], [0.0, 1324.0, 302.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dt = 0.2
    for rpy, yaw, translation in scenarios:
        _assert_motion(k, rpy, yaw, translation, dt, CAMERA_HEIGHT_M)
        expected = float(np.hypot(translation[0], translation[1]) / dt)
        posed = _motion_speed(k, rpy, yaw, translation, dt, CAMERA_HEIGHT_M, use_pose=True)
        if abs(posed - expected) > 0.05:
            raise RuntimeError(f"recoverPose speed {posed:.4f} m/s, expected {expected:.4f}")
    rpy, yaw, translation = scenarios[1]
    expected = float(np.hypot(translation[0], translation[1]) / dt)
    baseline = _reconstructed_speed(k, rpy, yaw, translation, dt, CAMERA_HEIGHT_M, CAMERA_HEIGHT_M)
    doubled = _reconstructed_speed(k, rpy, yaw, translation, dt, CAMERA_HEIGHT_M, CAMERA_HEIGHT_M * 2.0)
    if abs(baseline - expected) > max(1e-6, 1e-3 * expected):
        raise RuntimeError(f"pixel reconstruction speed {baseline:.4f} m/s, expected {expected:.4f}")
    if abs(doubled - 2.0 * baseline) > 1e-3:
        raise RuntimeError(f"speed did not scale with camera height: {doubled:.4f} vs {2.0 * baseline:.4f}")
    # Stuck asphalt tracks outnumber the road marks and carry little flow.
    # The weighted median has to follow the tracks that actually moved.
    stuck = weighted_median(
        np.array([0.0, 0.5, 1.0, 26.0, 27.0, 25.5]),
        np.array([1.0, 1.0, 1.0, 12.0, 14.0, 11.0]),
    )
    if not 24.0 < stuck < 28.0:
        raise RuntimeError(f"flow-weighted median followed the stuck tracks: {stuck}")


def _assert_motion(k: np.ndarray, rpy: np.ndarray, yaw: float, translation: np.ndarray, dt: float, height: float) -> None:
    """Horizontal speed of the calib origin.

    With mount pitch and yaw together, the openpilot extrinsic puts the road
    origin a few millimeters off the camera's vertical axis, so the recovered
    camera translation differs from the origin translation by that lever arm.
    A tenth of a percent is the gate. A flipped axis or a missed scale is not.
    """
    expected = float(np.hypot(translation[0], translation[1]) / dt)
    got = _motion_speed(k, rpy, yaw, translation, dt, height, use_pose=False)
    if abs(got - expected) > max(1e-6, 1e-3 * expected):
        raise RuntimeError(f"analytic speed {got} m/s, expected {expected}")


def _motion_speed(
    k: np.ndarray,
    rpy: np.ndarray,
    yaw: float,
    translation: np.ndarray,
    dt: float,
    height: float,
    use_pose: bool,
) -> float:
    import cv2

    ground, aloft = _synthetic_points()
    points0 = np.vstack([ground, aloft])
    yaw_rotation = rot_from_euler(np.array([0.0, 0.0, yaw]))
    points1 = (yaw_rotation.T @ (points0 - translation).T).T
    view_rotation = plane_extrinsic(rpy, height)[0]
    rotation = view_rotation @ yaw_rotation.T @ view_rotation.T
    view0 = _view_of(points0, rpy, height)
    view1 = _view_of(points1, rpy, height)
    if np.max(np.abs(view1 - (rotation @ view0.T).T - _expected_point_motion(view_rotation, rotation, yaw_rotation, translation, height))) > 1e-6:
        raise RuntimeError("view-frame motion identity failed")
    pixels0, depth0 = project_calib(points0, k, rpy, height)
    back = calib_from_view(backproject_ground(pixels0[: ground.shape[0]], k, rpy, height), rpy, height)
    if np.max(np.abs(back - ground)) > 1e-5:
        raise RuntimeError(f"ground round-trip failed, max error {np.max(np.abs(back - ground))}")
    if use_pose:
        ok = (depth0 > 0.5) & np.isfinite(pixels0).all(axis=1)
        pixels1, depth1 = project_calib(points1, k, rpy, height)
        ok = ok & (depth1 > 0.5) & np.isfinite(pixels1).all(axis=1)
        if int(ok.sum()) < MIN_TRACKS:
            raise RuntimeError("synthetic scene does not project in front of the camera")
        essential, inliers = cv2.findEssentialMat(
            pixels0[ok], pixels1[ok], k, method=cv2.RANSAC, prob=0.999, threshold=0.5,
        )
        if essential is None:
            raise RuntimeError("synthetic essential matrix failed")
        _count, rotation, _translation, _mask = cv2.recoverPose(essential[:3], pixels0[ok], pixels1[ok], k, mask=inliers)
        rotation = np.asarray(rotation, dtype=np.float64)
    ground_view0 = _view_of(ground, rpy, height)
    ground_view1 = _view_of(points1[: ground.shape[0]], rpy, height)
    if use_pose:
        pix0, _depth = project_calib(ground, k, rpy, height)
        pix1, _depth1 = project_calib(points1[: ground.shape[0]], k, rpy, height)
        ground_view0 = backproject_ground(pix0, k, rpy, height)
        ground_view1 = backproject_ground(pix1, k, rpy, height)
    motion = ground_view1 - (rotation @ ground_view0.T).T
    speed, _used = robust_speed(motion, rotation, rpy, dt)
    if speed is None:
        raise RuntimeError("synthetic speed was rejected")
    return speed


def _view_of(points: np.ndarray, rpy: np.ndarray, height: float) -> np.ndarray:
    rotation, translation = plane_extrinsic(rpy, height)
    return points @ rotation.T + translation


def _expected_point_motion(
    view_rotation: np.ndarray,
    rotation: np.ndarray,
    yaw_rotation: np.ndarray,
    translation: np.ndarray,
    height: float,
) -> np.ndarray:
    camera_offset = np.array([0.0, height, 0.0])
    return (np.eye(3) - rotation) @ camera_offset - view_rotation @ yaw_rotation.T @ translation


def _reconstructed_speed(
    k: np.ndarray,
    rpy: np.ndarray,
    yaw: float,
    translation: np.ndarray,
    dt: float,
    project_height: float,
    solve_height: float,
) -> float:
    """Project at ``project_height`` and back-project at ``solve_height``.

    A wrong height scales the metric translation by the same factor. The
    rotation does not depend on height.
    """
    ground, _aloft = _synthetic_points()
    yaw_rotation = rot_from_euler(np.array([0.0, 0.0, yaw]))
    moved = (yaw_rotation.T @ (ground - translation).T).T
    view_rotation = plane_extrinsic(rpy, project_height)[0]
    rotation = view_rotation @ yaw_rotation.T @ view_rotation.T
    pixels0, _depth0 = project_calib(ground, k, rpy, project_height)
    pixels1, _depth1 = project_calib(moved, k, rpy, project_height)
    view0 = backproject_ground(pixels0, k, rpy, solve_height)
    view1 = backproject_ground(pixels1, k, rpy, solve_height)
    speed, _used = robust_speed(view1 - (rotation @ view0.T).T, rotation, rpy, dt)
    if speed is None:
        raise RuntimeError("reconstructed speed was rejected")
    return speed


def _synthetic_points() -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(8.0, 28.0, 8)
    ys = np.linspace(-2.5, 2.5, 6)
    xx, yy = np.meshgrid(xs, ys)
    ground = np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)], axis=1)
    aloft = []
    for x in np.linspace(12.0, 30.0, 6):
        for y in np.linspace(-3.0, 3.0, 4):
            for z in (-0.6, -1.4):
                aloft.append([x, y, z])
    return ground, np.asarray(aloft, dtype=np.float64)


if __name__ == "__main__":
    sys.exit(main())
