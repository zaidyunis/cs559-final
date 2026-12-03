#!/usr/bin/env python3
"""Zero-shot VGGT ego-motion on the pinned comma5k narrow camera.

This does not train or fine-tune anything. It runs the published VGGT-1B
checkpoint (Wang et al., CVPR 2025) on short windows of ``fcamera.hevc``
and reads yaw rate and speed out of the predicted cameras. The weights are
loaded on a CUDA machine. ``--check`` does not download them.

Yaw rate
--------
VGGT's extrinsic is OpenCV camera-from-world: x right, y down, z forward,
the same view frame as ``classical_yaw.py``. Relative rotation from frame
i to frame j is ``R_j @ R_i.T``, which maps points the way ``recoverPose``
does (``X_j = R X_i``). Yaw rate is that rotation about the calibrated
down axis, divided by the timestamp step, via
``classical_yaw.yaw_rate_from_rotation``. Positive is a right turn. The
baseline inside each window is four frame steps (about 0.2 s at 20 fps),
the same step as the classical yaw script, and the rate is stored on the
center frame of that step. Rotation does not need a metric scale.

Speed
-----
VGGT's translation and depth share one arbitrary scale per window. They
are not meters. Metric scale comes from the ground plane and a known
camera height, the same prior as ``classical_speed.py``.

comma5k does not store a per-segment camera height. Openpilot's calibrator
(``selfdrive/locationd/calibrationd.py``, ``HEIGHT_INIT``) uses 1.22 m as
the road-camera height for the comma three / 3X (device types tici and
tizi) until a per-car height is learned. The pinned segments are tici and
tizi, so this script uses that prior: **1.22 m**.

Road pixels in the lower middle of each frame are unprojected with VGGT's
depth and intrinsics, transformed into the VGGT world with the predicted
extrinsic, and a RANSAC plane is fit to that cloud. The scale factor is
``1.22 / h``, where ``h`` is the median camera-to-plane distance in VGGT
units. Camera-center translation, times that factor, is the metric
displacement. Speed is the horizontal part in the calib frame (localizer
``rpy``, same extrinsic as the classical speed script), divided by the
timestamp step. It is a magnitude, comparable to ``speed_gt``. Speed
scales linearly with the 1.22 m assumption. A taller vehicle reads high
by the same factor.

CSV columns
-----------
Written with ``scripts/yaw_table.py`` to
``output/tables/<segment_id>_vggt.csv``. The columns, in order, are
``segment_id``, ``frame_index``, ``timestamp_s``, ``yaw_rate_est``,
``yaw_rate_gt``, ``speed_est``, ``speed_gt``. Both estimates are filled
when the window produced them. The classical scripts keep their own
files (``*_classical_yaw.csv`` leaves speed empty, ``*_classical_speed.csv``
leaves yaw empty). The file name is the method. There is no extra column.

Ground truth matches the other scripts: yaw is the localizer course
derivative, empty below 1 m/s, and speed is the magnitude of
``states[:, 7:10]``.

How to run
----------
The notebook ``notebooks/vggt_comma5k.ipynb`` is what to run. It needs a
Colab GPU (T4 or better). From a CUDA machine, after that install, from
the repository root:

    python scripts/vggt_ego.py

``--check`` only runs the synthetic yaw and scale tests and prints the
classical errors already in ``results/``. It does not load VGGT.

    python scripts/vggt_ego.py --check

``--max-windows 1`` is a one-window GPU smoke test. The default window is
5 frames and the default stride is 5, on the same 4 pinned segments as
``inspect_comma5k.py``. ``--count 3`` or ``--count 5`` stays inside the
3-5 segment limit.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from classical_speed import CAMERA_HEIGHT_M, speed_from_horizontal
from classical_yaw import (
    BASELINE_FRAMES,
    DEVICE_FROM_VIEW,
    DEVICE_TYPE_NAMES,
    MAX_YAW_RATE_RAD_S,
    MEDIAN_WINDOW,
    VIEW_FROM_DEVICE,
    download_needed,
    median_smooth,
    read_exact,
    rot_from_euler,
    sample_yaw_gt as sample_at_frames,
    yaw_rate_from_rotation,
)
from inspect_comma5k import (
    DEFAULT_SEGMENT_IDS,
    REPO_ID,
    ground_truth_series,
)
from yaw_table import COLUMNS, write_yaw_csv

VGGT_REPO = "https://github.com/facebookresearch/vggt.git"
VGGT_MODEL_ID = "facebook/VGGT-1B"
VGGT_WEIGHT_URL = "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"
VGGT_WIDTH = 518
PATCH = 14

# Lower-middle band of the VGGT input. On 1928x1208 fcamera the crop-mode
# resize is 518x322 and does not cut the sky or the hood, so this band is
# the road in front of a dashcam. It is an image fraction, not a distance:
# the metric band in classical_speed.py needs a scale we do not have yet.
ROAD_ROW = (0.48, 0.88)
ROAD_COL = (0.15, 0.85)
PLANE_ITERS = 256
MIN_PLANE_POINTS = 80
MIN_INLIER_FRACTION = 0.35
UP_ALIGNMENT = 0.75
HEIGHT_MAD_FRACTION = 0.30
MAX_ROAD_POINTS = 4000

WINDOW_FRAMES = BASELINE_FRAMES + 1
STRIDE_FRAMES = WINDOW_FRAMES

HEIGHT_SOURCE = (
    "openpilot selfdrive/locationd/calibrationd.py HEIGHT_INIT = 1.22 m, "
    "the comma three / 3X road-camera prior. comma5k does not store a per-segment height. "
    "VGGT translation and depth share an arbitrary scale. The scale factor is 1.22 m "
    "divided by the fitted ground-plane distance in VGGT units. "
    "Speed scales linearly with this height."
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=4, choices=(3, 4, 5), help="how many of the pinned segments to run (default 4)")
    parser.add_argument("--segment-id", action="append", dest="segment_ids", help="run these ids instead (pass 3 to 5 times)")
    parser.add_argument("--data-dir", type=Path, default=Path("data/comma5k"))
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--results-dir", type=Path, default=None, help="classical summaries and the VGGT summary (default: results/)")
    parser.add_argument("--window", type=int, default=WINDOW_FRAMES, help="frames per VGGT forward (default 5, the classical yaw baseline)")
    parser.add_argument("--stride", type=int, default=STRIDE_FRAMES, help="frames between windows (default 5)")
    parser.add_argument("--max-windows", type=int, default=0, help="stop each segment after this many windows (0 means the whole segment)")
    parser.add_argument("--vggt-root", type=Path, default=None, help="clone of facebookresearch/vggt")
    parser.add_argument("--check", action="store_true", help="synthetic yaw and scale tests only; do not download weights")
    args = parser.parse_args()

    results_dir = args.results_dir if args.results_dir is not None else default_results_dir()
    try:
        check_geometry(results_dir, verbose=args.check)
    except ModuleNotFoundError as exc:
        missing = exc.name or "a package"
        print(f"Missing {missing}. From the repository root: pip install -r requirements.txt")
        return 1
    if args.check:
        print("VGGT weights were not downloaded. Yaw and speed errors are computed when this script runs on a CUDA GPU.")
        print_classical_reference(results_dir)
        return 0

    if args.window < 2:
        parser.error("--window must be at least 2")
    if args.stride < 1:
        parser.error("--stride must be at least 1")
    try:
        import torch
    except ModuleNotFoundError:
        print("PyTorch is not installed. Run notebooks/vggt_comma5k.ipynb on a Colab GPU.")
        print("This script does not download VGGT weights on a machine without CUDA.")
        return 1
    if not torch.cuda.is_available():
        print("VGGT-1B needs a CUDA GPU. Run notebooks/vggt_comma5k.ipynb in Google Colab")
        print("with Runtime → Change runtime type → GPU. This script does not download the weights on CPU.")
        return 1
    if shutil.which("ffmpeg") is None:
        print("ffmpeg is required to decode fcamera.hevc.")
        print("  Ubuntu/Debian: sudo apt-get install -y ffmpeg")
        print("  macOS:         brew install ffmpeg")
        return 1
    if not add_vggt_path(args.vggt_root):
        return 1

    if args.segment_ids:
        segment_ids = args.segment_ids
        if not 3 <= len(segment_ids) <= 5:
            parser.error("pass 3 to 5 --segment-id values; this script does not download the full dataset")
    else:
        segment_ids = list(DEFAULT_SEGMENT_IDS[: args.count])

    plot_dir = args.output_dir / "plots"
    table_dir = args.output_dir / "tables"
    plot_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    print(f"VGGT-1B zero-shot on {len(segment_ids)} segment(s) from {REPO_ID}. No fine-tuning.")
    print(f"Window {args.window} frames, stride {args.stride}. Yaw baseline {min(BASELINE_FRAMES, args.window - 1)} frame step(s).")
    print(f"Speed scale: ground plane, camera height {CAMERA_HEIGHT_M:.2f} m (openpilot HEIGHT_INIT).")
    print(f"Data directory: {args.data_dir.resolve()}")

    try:
        model, dtype = load_model(torch)
    except ModuleNotFoundError as exc:
        missing = exc.name or "a package"
        print(f"Missing {missing} while importing VGGT.")
        print("Install einops, huggingface_hub, safetensors, and Pillow.")
        print("Do not install vggt/requirements.txt on Colab; it pins an older torch than the GPU wheel.")
        return 1
    summaries = []
    for segment_id in segment_ids:
        summaries.append(run_segment(
            segment_id, args.data_dir, table_dir, plot_dir, results_dir / "plots",
            model, dtype, args.window, args.stride, args.max_windows,
        ))
    summary_path = results_dir / "vggt_summary.json"
    write_summary(summary_path, summaries, results_dir, args.window, args.stride)
    print(f"\nSummary: {summary_path.resolve()}")
    print_comparison(summaries, results_dir)
    return 0 if any(item.get("yaw_mae_rad_s") is not None or item.get("speed_mae_m_s") is not None for item in summaries) else 1


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_results_dir() -> Path:
    cwd = Path("results")
    if (cwd / "classical_yaw_summary.json").exists():
        return cwd
    return repo_root() / "results"


def add_vggt_path(explicit: Path | None) -> bool:
    candidates = []
    if explicit is not None:
        candidates.append(explicit)
    if os.environ.get("VGGT_ROOT"):
        candidates.append(Path(os.environ["VGGT_ROOT"]))
    candidates.extend([Path("/content/vggt"), Path.cwd() / "vggt", repo_root().parent / "vggt"])
    for path in candidates:
        if (Path(path) / "vggt" / "models" / "vggt.py").exists():
            resolved = str(Path(path).resolve())
            if resolved not in sys.path:
                sys.path.insert(0, resolved)
            return True
    print("VGGT source was not found. The Colab notebook clones it and passes --vggt-root.")
    print(f"  git clone --depth 1 {VGGT_REPO}")
    return False


def load_model(torch):
    from vggt.models.vggt import VGGT

    device = "cuda"
    major = torch.cuda.get_device_capability()[0]
    dtype = torch.bfloat16 if major >= 8 else torch.float16
    print(f"Loading {VGGT_MODEL_ID} on {torch.cuda.get_device_name(0)} ({dtype}).")
    try:
        model = VGGT.from_pretrained(VGGT_MODEL_ID)
    except Exception as exc:
        print(f"  from_pretrained failed ({type(exc).__name__}: {exc})")
        print(f"  falling back to {VGGT_WEIGHT_URL}")
        model = VGGT()
        state = torch.hub.load_state_dict_from_url(VGGT_WEIGHT_URL, map_location="cpu")
        model.load_state_dict(state)
    # Camera and depth are the only heads this script reads. Dropping the
    # point and track heads skips those forwards. The checkpoint is still
    # the published one; nothing is trained.
    model.point_head = None
    model.track_head = None
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.to(device), dtype


def run_segment(segment_id, data_dir, table_dir, plot_dir, results_plot_dir, model, dtype, window, stride, max_windows) -> dict:
    print(f"\n======== segment {segment_id} ========")
    paths = download_needed(segment_id, data_dir)
    summary = {
        "segment_id": segment_id,
        "yaw_mae_rad_s": None,
        "yaw_mae_deg_s": None,
        "speed_mae_m_s": None,
        "camera_height_m": CAMERA_HEIGHT_M,
    }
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
    rpy = np.asarray(localizer["rpy"], dtype=np.float64).reshape(-1) if "rpy" in localizer else np.zeros(3)
    if rpy.shape[0] != 3:
        print(f"  localizer rpy has shape {rpy.shape}; treating the camera as aligned with the car")
        rpy = np.zeros(3)
    print(f"  camera {width}x{height} device={DEVICE_TYPE_NAMES.get(device_type, device_type)}")
    print(f"  camera height {CAMERA_HEIGHT_M:.2f} m (openpilot HEIGHT_INIT, not measured on this segment)")
    if "rpy" in localizer and np.asarray(localizer["rpy"]).size == 3:
        print(f"  using localizer rpy rad: roll {rpy[0]:.4f} pitch {rpy[1]:.4f} yaw {rpy[2]:.4f}")
    else:
        print("  localizer has no rpy; treating the camera down-axis as vertical")

    series = ground_truth_series(localizer)
    if series is None:
        summary["error"] = "no ground truth"
        return summary
    yaw_gt = sample_at_frames(frame_t, np.asarray(series["t_abs"], dtype=np.float64), np.asarray(series["yaw_rate"], dtype=np.float64))
    speed_gt = sample_at_frames(frame_t, np.asarray(series["t_abs"], dtype=np.float64), np.asarray(series["speed"], dtype=np.float64))

    yaw_est, speed_est, stats = estimate_segment(
        paths["fcamera.hevc"], frame_t, width, height, rpy, model, dtype, window, stride, max_windows,
    )
    table_path = write_yaw_csv(table_dir / f"{segment_id}_vggt.csv", rows_for(segment_id, frame_t, yaw_est, yaw_gt, speed_est, speed_gt))
    yaw_mae, yaw_count = mean_abs(yaw_est, yaw_gt)
    speed_mae, speed_count = mean_abs(speed_est, speed_gt)
    print(f"  vggt table: {table_path}")
    if yaw_count:
        print(
            f"  yaw mean absolute error {yaw_mae:.4f} rad/s ({np.degrees(yaw_mae):.2f} deg/s)"
            f" over {yaw_count} / {frame_t.shape[0]} frames"
        )
    else:
        print("  yaw mean absolute error: no frames with both an estimate and ground truth")
    if speed_count:
        print(f"  speed mean absolute error {speed_mae:.3f} m/s over {speed_count} / {frame_t.shape[0]} frames")
    else:
        print("  speed mean absolute error: no frames with both an estimate and ground truth")
    print(f"  windows {stats['windows']}, scale recovered on {stats['scales']}, scale rejected on {stats['scale_rejected']}")
    if stats["scales"]:
        print(f"  median scale (meters per VGGT unit) {stats['median_scale']:.4f}, median plane distance {stats['median_vggt_height']:.4f}")

    plot_path = plot_estimate(segment_id, frame_t, yaw_est, yaw_gt, speed_est, speed_gt, yaw_mae, speed_mae, plot_dir)
    if plot_path is not None:
        results_plot_dir.mkdir(parents=True, exist_ok=True)
        kept = results_plot_dir / plot_path.name
        kept.write_bytes(plot_path.read_bytes())
        print(f"  plot: {plot_path}")

    summary.update({
        "yaw_mae_rad_s": None if not np.isfinite(yaw_mae) else round(float(yaw_mae), 6),
        "yaw_mae_deg_s": None if not np.isfinite(yaw_mae) else round(float(np.degrees(yaw_mae)), 4),
        "speed_mae_m_s": None if not np.isfinite(speed_mae) else round(float(speed_mae), 4),
        "frames": int(frame_t.shape[0]),
        "yaw_estimates": int(np.isfinite(yaw_est).sum()),
        "speed_estimates": int(np.isfinite(speed_est).sum()),
        "yaw_compared": yaw_count,
        "speed_compared": speed_count,
        "windows": stats["windows"],
        "scales": stats["scales"],
        "scale_rejected": stats["scale_rejected"],
        "median_scale": None if stats["median_scale"] is None else round(stats["median_scale"], 6),
        "median_vggt_height": None if stats["median_vggt_height"] is None else round(stats["median_vggt_height"], 6),
        "device_type": DEVICE_TYPE_NAMES.get(device_type, device_type),
        "width": width,
        "height": height,
        "rpy_rad": [round(float(v), 6) for v in rpy],
        "window_frames": window,
        "stride_frames": stride,
        "yaw_baseline_frames": min(BASELINE_FRAMES, window - 1),
    })
    return summary


def estimate_segment(video, frame_t, width, height, rpy, model, dtype, window, stride, max_windows):
    import torch

    n_frames = int(frame_t.shape[0])
    starts = window_starts(n_frames, window, stride)
    if max_windows and max_windows > 0:
        starts = starts[:max_windows]
    yaw_slots = [[] for _ in range(n_frames)]
    speed_slots = [[] for _ in range(n_frames)]
    scales = []
    heights = []
    rejected = 0
    done = 0
    yaw_step = min(BASELINE_FRAMES, window - 1)
    if yaw_step < BASELINE_FRAMES:
        print(f"  yaw baseline is {yaw_step} frame step(s); the classical script uses {BASELINE_FRAMES}")
    print(f"  {len(starts)} window(s) of {window} frames")
    for start, frames in iter_windows(video, width, height, n_frames, starts, window):
        indices = list(range(start, start + window))
        prediction = predict_window(model, frames, dtype)
        yaws, speeds, scale_info = window_estimates(prediction, indices, frame_t, rpy, yaw_step, seed=start + 1)
        for index, value in yaws:
            yaw_slots[index].append(value)
        for index, value in speeds:
            speed_slots[index].append(value)
        if scale_info is None:
            rejected += 1
        else:
            scales.append(scale_info["scale"])
            heights.append(scale_info["vggt_height"])
        done += 1
        if done == 1:
            if scale_info is None:
                print("  first window: ground plane rejected, speed left empty, yaw still recorded")
            else:
                print(
                    f"  first window: VGGT plane distance {scale_info['vggt_height']:.4f}"
                    f" -> scale {scale_info['scale']:.4f} m per unit"
                    f" ({CAMERA_HEIGHT_M:.2f} m / distance)"
                )
        elif done % 25 == 0:
            print(f"  windows {done} / {len(starts)}")
        del frames
        if torch.cuda.is_available() and done % 20 == 0:
            torch.cuda.empty_cache()

    yaw_est = reduce_slots(yaw_slots)
    speed_est = reduce_slots(speed_slots)
    stats = {
        "windows": done,
        "scales": len(scales),
        "scale_rejected": rejected,
        "median_scale": None if not scales else float(np.median(scales)),
        "median_vggt_height": None if not heights else float(np.median(heights)),
    }
    return median_smooth(yaw_est, MEDIAN_WINDOW), median_smooth(speed_est, MEDIAN_WINDOW), stats


def window_starts(n_frames: int, window: int, stride: int) -> list[int]:
    starts = []
    start = 0
    while start + window <= n_frames:
        starts.append(start)
        start += stride
    return starts


def predict_window(model, frames, dtype):
    import torch
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    images = torch.from_numpy(np.ascontiguousarray(preprocess_rgb(frames))).to("cuda")
    try:
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=dtype):
                predictions = model(images)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        print("  CUDA out of memory. Rerun with a smaller --window. 5 is the default for a T4.")
        raise
    pose_enc = predictions["pose_enc"].float()
    extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])
    depth = predictions["depth"].float()
    depth_conf = predictions["depth_conf"].float()
    return {
        "extrinsic": extrinsic[0].detach().cpu().numpy(),
        "intrinsic": intrinsic[0].detach().cpu().numpy(),
        "depth": depth[0].detach().cpu().numpy(),
        "depth_conf": depth_conf[0].detach().cpu().numpy(),
    }


def preprocess_rgb(frames: list[np.ndarray]) -> np.ndarray:
    """RGB uint8 to float NCHW, matching VGGT ``load_and_preprocess_images`` mode ``crop``.

    Width becomes 518. Height keeps the aspect ratio and is a multiple of 14.
    A height above 518 is center-cropped. 1928x1208 narrow frames become 518x322
    with no vertical crop.
    """
    tensors = []
    for frame in frames:
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"expected HxWx3 RGB, got {frame.shape}")
        height, width = frame.shape[:2]
        new_width = VGGT_WIDTH
        new_height = round(height * (new_width / width) / PATCH) * PATCH
        new_height = max(int(new_height), PATCH)
        resized = resize_rgb(frame, new_width, new_height)
        if new_height > VGGT_WIDTH:
            start = (new_height - VGGT_WIDTH) // 2
            resized = resized[start:start + VGGT_WIDTH]
        array = resized.astype(np.float32) / 255.0
        tensors.append(np.transpose(array, (2, 0, 1)))
    stacked = np.stack(tensors, axis=0)
    if stacked.shape[0] != len(frames):
        raise RuntimeError("preprocess dropped a frame")
    return stacked


def resize_rgb(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    try:
        from PIL import Image

        image = Image.fromarray(frame)
        image = image.resize((width, height), Image.Resampling.BICUBIC)
        return np.asarray(image)
    except Exception:
        import cv2

        return cv2.resize(frame, (width, height), interpolation=cv2.INTER_CUBIC)


def iter_windows(video: Path, width: int, height: int, n_frames: int, starts: list[int], window: int):
    if not starts:
        return
    needed = set()
    for start in starts:
        needed.update(range(start, start + window))
    held: dict[int, np.ndarray] = {}
    cursor = 0
    for index, frame in enumerate(iter_rgb_frames(video, width, height)):
        if index >= n_frames:
            break
        if index not in needed:
            continue
        held[index] = frame
        while cursor < len(starts) and all((starts[cursor] + offset) in held for offset in range(window)):
            start = starts[cursor]
            yield start, [held[start + offset] for offset in range(window)]
            next_start = starts[cursor + 1] if cursor + 1 < len(starts) else start + window
            for offset in range(start, next_start):
                held.pop(offset, None)
            cursor += 1


def iter_rgb_frames(video: Path, width: int, height: int):
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-probesize", "5000000", "-analyzeduration", "5000000",
        "-f", "hevc", "-i", str(video),
        "-pix_fmt", "rgb24", "-fps_mode", "passthrough",
        "-f", "rawvideo", "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdout is not None
    frame_bytes = width * height * 3
    try:
        while True:
            raw = read_exact(proc.stdout, frame_bytes)
            if raw is None:
                break
            yield np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).copy()
    finally:
        proc.stdout.close()
        code = proc.wait(timeout=60)
        if code != 0:
            print(f"  ffmpeg exited {code} while decoding {video.name}")


def window_estimates(prediction, frame_indices, frame_t, rpy, yaw_step, seed: int):
    """Yaw and speed samples for one VGGT window.

    ``prediction`` has ``extrinsic`` (S, 3, 4), ``intrinsic`` (S, 3, 3),
    ``depth`` and ``depth_conf``. Yaw is scale-free. Speed is empty when the
    ground plane is rejected.
    """
    extrinsic = np.asarray(prediction["extrinsic"], dtype=np.float64)
    intrinsic = np.asarray(prediction["intrinsic"], dtype=np.float64)
    depth, depth_conf = squeeze_depth(prediction["depth"], prediction["depth_conf"])
    if depth.shape[0] != extrinsic.shape[0] or intrinsic.shape[0] != extrinsic.shape[0]:
        raise RuntimeError(
            f"VGGT sequence lengths disagree: depth {depth.shape}, intrinsic {intrinsic.shape}, extrinsic {extrinsic.shape}"
        )
    scale_info = recover_scale(depth, depth_conf, intrinsic, extrinsic, seed)
    scale = None if scale_info is None else scale_info["scale"]
    yaws = []
    speeds = []
    count = extrinsic.shape[0]
    for local_start in range(0, count - yaw_step):
        local_end = local_start + yaw_step
        global_start = frame_indices[local_start]
        global_end = frame_indices[local_end]
        dt = float(frame_t[global_end] - frame_t[global_start])
        rotation, _delta = relative_motion(extrinsic[local_start], extrinsic[local_end])
        yaw = yaw_from_relative(rotation, dt, rpy)
        if yaw is not None:
            center = frame_indices[local_start + yaw_step // 2]
            yaws.append((center, yaw))
    for local_start in range(count - 1):
        local_end = local_start + 1
        global_start = frame_indices[local_start]
        global_end = frame_indices[local_end]
        dt = float(frame_t[global_end] - frame_t[global_start])
        # Consecutive fcamera frames are about 0.05 s. A step outside this
        # range is a dropped or repeated timestamp, not a speed sample.
        if not (0.02 <= dt <= 0.5):
            continue
        _rotation, delta = relative_motion(extrinsic[local_start], extrinsic[local_end])
        if scale is None:
            continue
        speed = speed_from_delta(delta, scale, dt, rpy)
        if speed is not None:
            speeds.append((global_start, speed))
    return yaws, speeds, scale_info


def yaw_from_relative(rotation: np.ndarray, dt: float, rpy: np.ndarray) -> float | None:
    if not (0.02 <= dt <= 1.0):
        return None
    yaw = yaw_rate_from_rotation(rotation, dt, rpy)
    if yaw is None or abs(yaw) > MAX_YAW_RATE_RAD_S:
        return None
    return yaw


def relative_motion(ext_i: np.ndarray, ext_j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Point-mapping rotation and camera-center displacement in camera i.

    Extrinsics are camera-from-world ``[R|t]``. The rotation maps a point in
    camera i into camera j. The displacement is where the camera center
    moved, expressed in camera i, in the same units as the extrinsic.
    """
    rotation_i = ext_i[:3, :3]
    translation_i = ext_i[:3, 3]
    rotation_j = ext_j[:3, :3]
    translation_j = ext_j[:3, 3]
    rotation = rotation_j @ rotation_i.T
    center_i = -rotation_i.T @ translation_i
    center_j = -rotation_j.T @ translation_j
    delta_view = rotation_i @ (center_j - center_i)
    return rotation, delta_view


def speed_from_delta(delta_view: np.ndarray, scale: float, dt: float, rpy: np.ndarray) -> float | None:
    calib = calib_displacement(delta_view, scale, rpy)
    return speed_from_horizontal(float(calib[0]), float(calib[1]), dt)


def calib_displacement(delta_view: np.ndarray, scale: float, rpy: np.ndarray) -> np.ndarray:
    """Camera-center motion in the calib frame, in meters.

    ``delta_view`` is in the OpenCV view frame. ``scale`` takes VGGT units
    to meters. Calib x is forward and y is right, after the localizer mount.
    """
    metric = np.asarray(delta_view, dtype=np.float64) * float(scale)
    device = DEVICE_FROM_VIEW @ metric
    return rot_from_euler(np.asarray(rpy, dtype=np.float64).reshape(3)).T @ device


def metric_scale(vggt_height: float, camera_height_m: float = CAMERA_HEIGHT_M) -> float:
    """Meters per VGGT unit. Linear in the assumed camera height."""
    return float(camera_height_m) / float(vggt_height)


def recover_scale(depth, depth_conf, intrinsic, extrinsic, seed: int) -> dict | None:
    """Ground-plane scale for one window. None when the plane is not the road."""
    depth, depth_conf = squeeze_depth(depth, depth_conf)
    gathered = road_points_world(depth, depth_conf, intrinsic, extrinsic)
    if gathered is None:
        return None
    points, downs, centers = gathered
    rng = np.random.default_rng(seed)
    if points.shape[0] > MAX_ROAD_POINTS:
        points = points[rng.choice(points.shape[0], size=MAX_ROAD_POINTS, replace=False)]
    plane = ransac_plane(points, rng)
    if plane is None:
        return None
    normal, offset = plane
    return scale_from_plane(normal, offset, downs, centers)


def squeeze_depth(depth, depth_conf) -> tuple[np.ndarray, np.ndarray]:
    depth = np.asarray(depth, dtype=np.float64)
    conf = np.asarray(depth_conf, dtype=np.float64)
    if depth.ndim == 4 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    elif depth.ndim == 4 and depth.shape[1] == 1:
        depth = depth[:, 0]
    if conf.ndim == 4 and conf.shape[-1] == 1:
        conf = conf[..., 0]
    elif conf.ndim == 4 and conf.shape[1] == 1:
        conf = conf[:, 0]
    return depth, conf


def road_points_world(depth, depth_conf, intrinsic, extrinsic):
    clouds = []
    downs = []
    centers = []
    for index in range(depth.shape[0]):
        height, width = depth[index].shape
        row0, row1 = int(height * ROAD_ROW[0]), int(height * ROAD_ROW[1])
        col0, col1 = int(width * ROAD_COL[0]), int(width * ROAD_COL[1])
        if row1 <= row0 or col1 <= col0:
            continue
        band_depth = depth[index, row0:row1, col0:col1]
        band_conf = depth_conf[index, row0:row1, col0:col1]
        valid = np.isfinite(band_depth) & (band_depth > 1e-4)
        finite_conf = band_conf[np.isfinite(band_conf)]
        if finite_conf.size:
            cutoff = float(np.percentile(finite_conf, 40))
            valid = valid & np.isfinite(band_conf) & (band_conf >= cutoff)
        rows, cols = np.where(valid)
        if rows.size == 0:
            continue
        step = max(1, int(rows.size // 1500))
        rows = rows[::step] + row0
        cols = cols[::step] + col0
        z = depth[index, rows, cols]
        matrix = intrinsic[index]
        focal_x, focal_y = float(matrix[0, 0]), float(matrix[1, 1])
        if abs(focal_x) < 1e-6 or abs(focal_y) < 1e-6:
            continue
        camera = np.stack([
            (cols - matrix[0, 2]) * z / focal_x,
            (rows - matrix[1, 2]) * z / focal_y,
            z,
        ], axis=1)
        rotation = extrinsic[index, :3, :3]
        translation = extrinsic[index, :3, 3]
        world = (camera - translation.reshape(1, 3)) @ rotation
        finite = np.isfinite(world).all(axis=1)
        if not finite.any():
            continue
        clouds.append(world[finite])
        downs.append(rotation[1].copy())
        centers.append(-rotation.T @ translation)
    if not clouds:
        return None
    return np.concatenate(clouds, axis=0), np.stack(downs), np.stack(centers)


def ransac_plane(points: np.ndarray, rng: np.random.Generator):
    count = points.shape[0]
    if count < 3:
        return None
    origin = np.median(points, axis=0)
    spread = float(np.median(np.linalg.norm(points - origin, axis=1)))
    thresh = max(spread * 0.02, 1e-6)
    best_inliers = None
    best_count = 0
    for _ in range(PLANE_ITERS):
        choice = rng.choice(count, size=3, replace=False)
        tri = points[choice]
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        length = float(np.linalg.norm(normal))
        if length < 1e-10:
            continue
        normal = normal / length
        offset = -float(normal @ tri[0])
        inliers = np.abs(points @ normal + offset) < thresh
        inlier_count = int(inliers.sum())
        if inlier_count > best_count:
            best_count = inlier_count
            best_inliers = inliers
    minimum = max(MIN_PLANE_POINTS, int(MIN_INLIER_FRACTION * count))
    if best_inliers is None or best_count < minimum:
        return None
    subset = points[best_inliers]
    center = subset.mean(axis=0)
    _singular, _values, vh = np.linalg.svd(subset - center, full_matrices=False)
    normal = vh[-1]
    length = float(np.linalg.norm(normal))
    if length < 1e-10:
        return None
    normal = normal / length
    offset = -float(normal @ center)
    return normal, offset


def scale_from_plane(normal, offset, downs, centers) -> dict | None:
    down = np.mean(downs, axis=0)
    down_norm = float(np.linalg.norm(down))
    if down_norm < 1e-8:
        return None
    down = down / down_norm
    # Camera +y is down in OpenCV. Flip the plane so its normal points up.
    if float(normal @ down) > 0.0:
        normal = -normal
        offset = -offset
    alignment = float((-down) @ normal)
    if alignment < UP_ALIGNMENT:
        return None
    heights = centers @ normal + offset
    if not np.isfinite(heights).all():
        return None
    median_height = float(np.median(heights))
    if median_height <= 1e-4:
        return None
    deviation = float(np.median(np.abs(heights - median_height)))
    if deviation > HEIGHT_MAD_FRACTION * median_height:
        return None
    return {
        "scale": metric_scale(median_height),
        "vggt_height": median_height,
        "alignment": alignment,
    }


def reduce_slots(slots: list[list[float]]) -> np.ndarray:
    values = np.full(len(slots), np.nan)
    for index, samples in enumerate(slots):
        if samples:
            values[index] = float(np.median(samples))
    return values


def mean_abs(estimate: np.ndarray, truth: np.ndarray) -> tuple[float, int]:
    compared = np.isfinite(estimate) & np.isfinite(truth)
    count = int(compared.sum())
    if count == 0:
        return float("nan"), 0
    return float(np.mean(np.abs(estimate[compared] - truth[compared]))), count


def rows_for(segment_id, frame_t, yaw_est, yaw_gt, speed_est, speed_gt) -> list[dict]:
    rows = []
    for index, (timestamp, yaw, yaw_truth, speed, speed_truth) in enumerate(zip(frame_t, yaw_est, yaw_gt, speed_est, speed_gt)):
        rows.append({
            "segment_id": segment_id,
            "frame_index": index,
            "timestamp_s": float(timestamp),
            "yaw_rate_est": float(yaw),
            "yaw_rate_gt": float(yaw_truth),
            "speed_est": float(speed),
            "speed_gt": float(speed_truth),
        })
    return rows


def plot_estimate(segment_id, frame_t, yaw_est, yaw_gt, speed_est, speed_gt, yaw_mae, speed_mae, plot_dir: Path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"  plot failed: {type(exc).__name__}: {exc}")
        return None
    time_s = frame_t - frame_t[0]
    figure, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, constrained_layout=True)
    axes[0].plot(time_s, speed_gt, color="#b85c38", linewidth=1.0, label="ground truth")
    axes[0].plot(time_s, speed_est, color="#1f4e79", linewidth=1.0, label="VGGT + 1.22 m")
    axes[0].set_ylabel("speed (m/s)")
    speed_text = f"{speed_mae:.2f} m/s" if np.isfinite(speed_mae) else "n/a"
    axes[0].set_title(f"speed, mean absolute error {speed_text}")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")
    axes[1].plot(time_s, yaw_gt, color="#b85c38", linewidth=1.0, label="ground truth")
    axes[1].plot(time_s, yaw_est, color="#1f4e79", linewidth=1.0, label="VGGT rotation")
    axes[1].set_ylabel("yaw rate (rad/s)")
    axes[1].set_xlabel("time from segment start (s)")
    yaw_text = f"{yaw_mae:.4f} rad/s" if np.isfinite(yaw_mae) else "n/a"
    axes[1].set_title(f"yaw rate, mean absolute error {yaw_text}")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")
    figure.suptitle(f"{segment_id} VGGT zero-shot, height {CAMERA_HEIGHT_M:.2f} m", fontsize=11)
    plot_path = plot_dir / f"{segment_id}_vggt.png"
    figure.savefig(plot_path, dpi=100)
    plt.close(figure)
    return plot_path


def load_classical_reference(results_dir: Path) -> dict:
    yaw_path = results_dir / "classical_yaw_summary.json"
    speed_path = results_dir / "classical_speed_summary.json"
    if not yaw_path.exists() or not speed_path.exists():
        raise RuntimeError(f"classical summaries are missing under {results_dir}")
    yaw_payload = json.loads(yaw_path.read_text())
    speed_payload = json.loads(speed_path.read_text())
    yaw = {}
    for item in yaw_payload["segments"]:
        if item.get("mae_deg_s") is not None:
            yaw[item["segment_id"]] = float(item["mae_deg_s"])
    speed = {}
    for item in speed_payload["segments"]:
        if item.get("mae_m_s") is not None:
            speed[item["segment_id"]] = float(item["mae_m_s"])
    if not yaw or not speed:
        raise RuntimeError("classical summaries have no mean absolute errors")
    return {"yaw_deg_s": yaw, "speed_m_s": speed}


def print_classical_reference(results_dir: Path) -> None:
    reference = load_classical_reference(results_dir)
    yaw_values = list(reference["yaw_deg_s"].values())
    speed_values = list(reference["speed_m_s"].values())
    print(f"Classical yaw MAE on these segments: {min(yaw_values):.2f} to {max(yaw_values):.2f} deg/s")
    print(f"Classical speed MAE on these segments: {min(speed_values):.2f} to {max(speed_values):.2f} m/s")
    print(f"{'segment':<34} {'yaw deg/s':>10} {'speed m/s':>10}")
    for segment_id in reference["yaw_deg_s"]:
        yaw = reference["yaw_deg_s"].get(segment_id)
        speed = reference["speed_m_s"].get(segment_id)
        yaw_text = f"{yaw:.2f}" if yaw is not None else ""
        speed_text = f"{speed:.2f}" if speed is not None else ""
        print(f"{segment_id:<34} {yaw_text:>10} {speed_text:>10}")


def print_comparison(summaries: list[dict], results_dir: Path) -> None:
    reference = load_classical_reference(results_dir)
    yaw_values = list(reference["yaw_deg_s"].values())
    speed_values = list(reference["speed_m_s"].values())
    print("\nMean absolute error, VGGT against the same ground truth as the classical scripts.")
    print(f"Classical yaw MAE on these segments: {min(yaw_values):.2f} to {max(yaw_values):.2f} deg/s")
    print(f"Classical speed MAE on these segments: {min(speed_values):.2f} to {max(speed_values):.2f} m/s")
    header = f"{'segment':<34} {'yaw vggt':>10} {'yaw classical':>14} {'speed vggt':>12} {'speed classical':>16}"
    print(header)
    for item in summaries:
        segment_id = item["segment_id"]
        yaw_vggt = item.get("yaw_mae_deg_s")
        speed_vggt = item.get("speed_mae_m_s")
        yaw_classical = reference["yaw_deg_s"].get(segment_id)
        speed_classical = reference["speed_m_s"].get(segment_id)
        print(
            f"{segment_id:<34} "
            f"{_fmt(yaw_vggt, 2):>10} {_fmt(yaw_classical, 2):>14} "
            f"{_fmt(speed_vggt, 2):>12} {_fmt(speed_classical, 2):>16}"
        )


def _fmt(value, decimals: int) -> str:
    if value is None or not np.isfinite(value):
        return ""
    return f"{value:.{decimals}f}"


def write_summary(path: Path, summaries: list[dict], results_dir: Path, window: int, stride: int) -> None:
    reference = load_classical_reference(results_dir)
    payload = {
        "method": (
            "VGGT-1B zero-shot. Yaw rate from relative rotation about the calibrated down axis. "
            "Speed from VGGT translation with scale from the ground plane and a 1.22 m camera height. "
            "No training and no fine-tuning."
        ),
        "model": VGGT_MODEL_ID,
        "camera_height_m": CAMERA_HEIGHT_M,
        "camera_height_source": HEIGHT_SOURCE,
        "yaw_baseline_frames": BASELINE_FRAMES,
        "window_frames": window,
        "stride_frames": stride,
        "median_window": MEDIAN_WINDOW,
        "positive_yaw": "right turn, matching inspect_comma5k course rate",
        "ground_truth": "yaw: localizer course derivative; speed: magnitude of states[:, 7:10]",
        "classical_yaw_mae_deg_s": reference["yaw_deg_s"],
        "classical_speed_mae_m_s": reference["speed_m_s"],
        "segments": summaries,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def check_geometry(results_dir: Path, verbose: bool = False) -> None:
    """Synthetic road and the committed classical summaries. No VGGT weights."""
    reference = load_classical_reference(results_dir)
    yaw_values = list(reference["yaw_deg_s"].values())
    speed_values = list(reference["speed_m_s"].values())
    if not (min(yaw_values) < 0.5 and max(yaw_values) > 4.0):
        raise RuntimeError(f"classical yaw span looks wrong: {min(yaw_values):.2f} to {max(yaw_values):.2f}")
    if not (min(speed_values) < 1.3 and max(speed_values) > 3.5):
        raise RuntimeError(f"classical speed span looks wrong: {min(speed_values):.2f} to {max(speed_values):.2f}")

    psi = 0.02
    dt = 0.2
    rotation = right_turn_rotation(psi)
    yaw = yaw_rate_from_rotation(rotation, dt, np.zeros(3))
    if yaw is None or abs(yaw - psi / dt) > 1e-6:
        raise RuntimeError(f"yaw sign check failed: got {yaw}, expected {psi / dt}")

    identity = np.eye(3)
    ext_i = extrinsic_from_center(identity, np.zeros(3))
    ext_j = extrinsic_from_center(rotation, np.zeros(3))
    relative, _delta = relative_motion(ext_i, ext_j)
    yaw = yaw_rate_from_rotation(relative, dt, np.zeros(3))
    if yaw is None or abs(yaw - psi / dt) > 1e-6:
        raise RuntimeError(f"extrinsic yaw sign check failed: got {yaw}, expected {psi / dt}")

    rpy = np.array([0.01, 0.08, -0.02])
    delta_calib = np.array([4.0, 0.2, 0.05])
    delta_view = VIEW_FROM_DEVICE @ rot_from_euler(rpy) @ delta_calib
    got = calib_displacement(delta_view, 1.0, rpy)
    if np.max(np.abs(got - delta_calib)) > 1e-8:
        raise RuntimeError(f"calib displacement round trip failed: {got}")
    expected_speed = float(np.hypot(delta_calib[0], delta_calib[1]) / dt)
    speed = speed_from_delta(delta_view, 1.0, dt, rpy)
    if speed is None or abs(speed - expected_speed) > 1e-6:
        raise RuntimeError(f"rpy speed {speed}, expected {expected_speed}")

    if abs(metric_scale(0.5, 1.22) - 2.44) > 1e-12:
        raise RuntimeError("metric scale is not 1.22 / VGGT height")
    if abs(metric_scale(0.5, 2.44) / metric_scale(0.5, 1.22) - 2.0) > 1e-12:
        raise RuntimeError("speed scale is not linear in the assumed camera height")

    _check_flat_road()
    _check_scale_invariance()
    _check_wall_rejected()
    _check_table_columns()
    _check_preprocess_shape()
    if verbose:
        print("geometry check passed")
        print(f"shared CSV columns: {', '.join(COLUMNS)}")


def right_turn_rotation(psi: float) -> np.ndarray:
    """View-frame rotation whose yaw rate is ``+psi / dt``. Same matrix as ``classical_yaw.check_yaw_sign``."""
    cosine, sine = np.cos(psi), np.sin(psi)
    body = np.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return VIEW_FROM_DEVICE @ body.T @ DEVICE_FROM_VIEW


def extrinsic_from_center(rotation_w2c: np.ndarray, center: np.ndarray) -> np.ndarray:
    extrinsic = np.zeros((3, 4), dtype=np.float64)
    extrinsic[:3, :3] = rotation_w2c
    extrinsic[:3, 3] = -rotation_w2c @ np.asarray(center, dtype=np.float64)
    return extrinsic


def _check_flat_road() -> None:
    """A flat road at a known VGGT height must come back as metric speed and a right-turn yaw."""
    height_units = 0.5
    step_z = 0.2
    dt = 0.05
    psi = 0.002
    frames = 5
    scale = metric_scale(height_units)
    expected_speed = step_z * scale / dt
    expected_yaw = psi / dt
    prediction, timestamps, indices = _synthetic_drive(height_units, step_z, dt, psi, frames, scale_factor=1.0)
    yaws, speeds, info = window_estimates(prediction, indices, timestamps, np.zeros(3), BASELINE_FRAMES, seed=1)
    if info is None or abs(info["vggt_height"] - height_units) > 1e-3:
        raise RuntimeError(f"plane height {None if info is None else info['vggt_height']}, expected {height_units}")
    if abs(info["scale"] - scale) > 1e-3:
        raise RuntimeError(f"scale {info['scale']}, expected {scale}")
    if len(yaws) != 1 or yaws[0][0] != indices[BASELINE_FRAMES // 2]:
        raise RuntimeError(f"yaw should sit on the center frame, got {yaws}")
    if abs(yaws[0][1] - expected_yaw) > 1e-4:
        raise RuntimeError(f"yaw rate {yaws[0][1]}, expected {expected_yaw}")
    if len(speeds) != frames - 1:
        raise RuntimeError(f"expected {frames - 1} speed samples, got {len(speeds)}")
    for index, speed in speeds:
        if index not in indices[:-1] or abs(speed - expected_speed) > 0.05:
            raise RuntimeError(f"speed {speed} at {index}, expected {expected_speed}")
        if speed > 50:
            raise RuntimeError("synthetic speed was not rejected as too fast; the expected value is under the cap")


def _check_scale_invariance() -> None:
    """Doubling VGGT depth and translation must not change the metric speed."""
    base, timestamps, indices = _synthetic_drive(0.5, 0.2, 0.05, 0.002, 5, scale_factor=1.0)
    doubled, _timestamps, _indices = _synthetic_drive(0.5, 0.2, 0.05, 0.002, 5, scale_factor=2.0)
    _yaws, speeds, info = window_estimates(base, indices, timestamps, np.zeros(3), BASELINE_FRAMES, seed=2)
    _yaws2, speeds2, info2 = window_estimates(doubled, indices, timestamps, np.zeros(3), BASELINE_FRAMES, seed=2)
    if info is None or info2 is None:
        raise RuntimeError("scaled scene lost the ground plane")
    if abs(info2["vggt_height"] - 2.0 * info["vggt_height"]) > 1e-3:
        raise RuntimeError(f"plane distance did not follow the scene scale: {info2['vggt_height']} vs {2 * info['vggt_height']}")
    for (_index, speed), (_index2, speed2) in zip(speeds, speeds2):
        if abs(speed - speed2) > 0.05:
            raise RuntimeError(f"metric speed changed with VGGT scale: {speed} vs {speed2}")


def _check_wall_rejected() -> None:
    """A fronto-parallel wall is not a ground plane, so speed stays empty."""
    height, width = 40, 56
    intrinsic = _synthetic_intrinsic(height, width)
    depth = np.full((1, height, width), 5.0)
    conf = np.ones_like(depth)
    extrinsic = extrinsic_from_center(np.eye(3), np.zeros(3))[None]
    info = recover_scale(depth, conf, intrinsic[None], extrinsic, seed=3)
    if info is not None:
        raise RuntimeError(f"a wall was accepted as the ground, height {info['vggt_height']}")


def _synthetic_drive(height_units, step_z, dt, psi, frames, scale_factor):
    """Constant forward speed and right-turn rate on the plane y = height."""
    image_h, image_w = 40, 56
    intrinsic = _synthetic_intrinsic(image_h, image_w)
    rotation = np.eye(3)
    center = np.zeros(3)
    step = right_turn_rotation(psi)
    delta_view = np.array([0.0, 0.0, step_z * scale_factor])
    extrinsics = []
    for frame in range(frames):
        extrinsics.append(extrinsic_from_center(rotation, center))
        center = center + rotation.T @ delta_view
        rotation = step @ rotation
    extrinsics = np.stack(extrinsics)
    # Plane y = height in the first camera, which starts as the world frame.
    normal = np.array([0.0, -1.0, 0.0])
    offset = height_units * scale_factor
    depths = []
    for extrinsic in extrinsics:
        depths.append(_depth_of_plane(image_h, image_w, intrinsic, extrinsic, normal, offset))
    depth = np.stack(depths)
    rng = np.random.default_rng(0)
    for index in range(frames):
        rows, cols = np.where(depth[index] > 0)
        take = rng.choice(rows.shape[0], size=max(1, rows.shape[0] // 8), replace=False)
        depth[index, rows[take], cols[take]] = 80.0 * scale_factor
    conf = np.ones_like(depth)
    prediction = {
        "extrinsic": extrinsics,
        "intrinsic": np.broadcast_to(intrinsic, (frames, 3, 3)).copy(),
        "depth": depth,
        "depth_conf": conf,
    }
    timestamps = np.arange(frames, dtype=np.float64) * dt
    return prediction, timestamps, list(range(frames))


def _synthetic_intrinsic(height: int, width: int) -> np.ndarray:
    focal = 70.0
    return np.array([
        [focal, 0.0, width / 2.0],
        [0.0, focal, height / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def _depth_of_plane(height, width, intrinsic, extrinsic, normal, offset) -> np.ndarray:
    """Z-depth of the plane ``normal · X + offset = 0``. Non-positive hits are 0."""
    rotation = extrinsic[:3, :3]
    center = -rotation.T @ extrinsic[:3, 3]
    rows, cols = np.mgrid[0:height, 0:width]
    direction = np.stack([
        (cols - intrinsic[0, 2]) / intrinsic[0, 0],
        (rows - intrinsic[1, 2]) / intrinsic[1, 1],
        np.ones((height, width), dtype=np.float64),
    ], axis=-1)
    direction_world = direction @ rotation
    denom = direction_world @ normal
    numer = -(float(normal @ center) + float(offset))
    depth = np.zeros((height, width), dtype=np.float64)
    good = np.abs(denom) > 1e-8
    hit = np.zeros((height, width), dtype=np.float64)
    hit[good] = numer / denom[good]
    keep = good & (hit > 0.05)
    depth[keep] = hit[keep]
    return depth


def _check_table_columns() -> None:
    import tempfile

    rows = [{
        "segment_id": "abc",
        "frame_index": 0,
        "timestamp_s": 1.5,
        "yaw_rate_est": 0.01,
        "yaw_rate_gt": float("nan"),
        "speed_est": 3.5,
        "speed_gt": 3.25,
        "method": "vggt",
    }]
    with tempfile.TemporaryDirectory() as tmp:
        path = write_yaw_csv(Path(tmp) / "abc_vggt.csv", rows)
        lines = path.read_text().splitlines()
    if lines[0] != ",".join(COLUMNS):
        raise RuntimeError(f"CSV header {lines[0]}")
    if lines[0] != "segment_id,frame_index,timestamp_s,yaw_rate_est,yaw_rate_gt,speed_est,speed_gt":
        raise RuntimeError("shared columns changed")
    if ",," not in lines[1]:
        raise RuntimeError(f"missing yaw ground truth should be an empty cell: {lines[1]}")
    if "vggt" in lines[1]:
        raise RuntimeError("method leaked into the shared CSV")


def _check_preprocess_shape() -> None:
    frame = np.zeros((1208, 1928, 3), dtype=np.uint8)
    tensor = preprocess_rgb([frame, frame])
    if tensor.shape != (2, 3, 322, 518):
        raise RuntimeError(f"1928x1208 should become 518x322, got {tensor.shape}")
    if tensor.dtype != np.float32:
        raise RuntimeError(f"VGGT input should be float32, got {tensor.dtype}")


if __name__ == "__main__":
    sys.exit(main())
