#!/usr/bin/env python3
"""Download a few comma5k segments and plot dataset ground-truth motion.

This does not train a model, and it does not run KLT or VGGT. Yaw rate from
a later monocular method is scale-free; speed needs scale recovery. This
script only plots the dataset localizer.

Setup
-----
    python -m venv .venv
    source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
    pip install -r requirements.txt

HEVC decode uses ffmpeg (ffprobe). If it is missing:

    # Ubuntu/Debian
    sudo apt-get install -y ffmpeg
    # macOS
    brew install ffmpeg

PyAV is an optional fallback decoder (not in requirements.txt):

    pip install av

Run, from the repository root
-----------------------------
    python scripts/inspect_comma5k.py

That downloads 4 segments. Pass ``--count 3`` or ``--count 5`` to stay inside
the 3-5 segment limit. Files go to ``data/comma5k/`` and plots to
``output/plots/``. Both directories are gitignored.

The ground-truth series is also written through ``scripts/yaw_table.py``
to ``output/tables/<segment_id>_localizer_gt.csv``. Those columns are the
same ones ``classical_yaw.py`` and ``classical_speed.py`` fill. Here
``frame_index``, ``yaw_rate_est``, and ``speed_est`` are empty: the rows
are localizer samples, not camera frames, and this script does not
estimate yaw or speed. ``timestamp_s`` is the absolute localizer time,
``yaw_rate_gt`` is the course derivative, and ``speed_gt`` is the velocity
magnitude.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from yaw_table import write_yaw_csv

REPO_ID = "commaai/comma5k"
# Lexical prefix of data/ on commaai/comma5k. Only these ids are ever fetched.
DEFAULT_SEGMENT_IDS = (
    "0015e2f94f91f4ea43daf124f05fe861",
    "001774ef60cf6c43657cd317035fae58",
    "001fe1e53f1d0bb6652b01e10fe33513",
    "002c388a95dba92f8a990e0cf5d259ea",
    "0035732b095159931ffcd153fdaa5f25",
)
SEGMENT_FILES = (
    "fcamera.hevc",
    "ecamera.hevc",
    "rlog.zst",
    "localizer.safetensors",
    "frame_info.safetensors",
)
CAMERAS = (
    ("fcamera.hevc", "narrow road (fcamera)"),
    ("ecamera.hevc", "wide road (ecamera)"),
)
RLOG_CANDIDATES = ("rlog.zst", "rlog.bz2", "rlog")
# Course from velocity is meaningless while the car is stopped or creeping.
MIN_HORIZONTAL_SPEED_MPS = 1.0

# WGS84
_A = 6378137.0
_F = 1.0 / 298.257223563
_E2 = _F * (2.0 - _F)
_B = _A * (1.0 - _F)
_EP2 = (_A * _A - _B * _B) / (_B * _B)

SCHEMA_DIR = Path(__file__).resolve().parent / "cereal"
_EVENT_SCHEMA = None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=4, choices=(3, 4, 5), help="how many of the pinned segments to download (default 4)")
    parser.add_argument("--segment-id", action="append", dest="segment_ids", help="download these ids instead (pass 3 to 5 times)")
    parser.add_argument("--data-dir", type=Path, default=Path("data/comma5k"))
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    args = parser.parse_args()

    if args.segment_ids:
        segment_ids = args.segment_ids
        if not 3 <= len(segment_ids) <= 5:
            parser.error("pass 3 to 5 --segment-id values; this script does not download the full dataset")
    else:
        segment_ids = list(DEFAULT_SEGMENT_IDS[: args.count])

    plot_dir = args.output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {len(segment_ids)} segment(s) from {REPO_ID} (not the full dataset).")
    print(f"Data directory: {args.data_dir.resolve()}")
    print(f"Plot directory: {plot_dir.resolve()}")

    for segment_id in segment_ids:
        inspect_segment(segment_id, args.data_dir, plot_dir)
    return 0


def inspect_segment(segment_id: str, data_dir: Path, plot_dir: Path) -> None:
    print(f"\n======== segment {segment_id} ========")
    paths = download_segment(segment_id, data_dir)
    print_resolution(paths)
    tensors = print_safetensors(paths)
    print_rlog(paths)
    summarize_and_plot(segment_id, tensors, plot_dir)


def download_segment(segment_id: str, data_dir: Path) -> dict[str, Path | None]:
    from huggingface_hub import hf_hub_download

    paths: dict[str, Path | None] = {}
    for name in SEGMENT_FILES:
        repo_path = f"data/{segment_id}/{name}"
        print(f"  fetch {repo_path}")
        try:
            local = hf_hub_download(
                repo_id=REPO_ID,
                repo_type="dataset",
                filename=repo_path,
                local_dir=str(data_dir),
            )
        except Exception as exc:  # missing file on one segment should not abort the rest
            print(f"    FAILED: {type(exc).__name__}: {exc}")
            paths[name] = None
            continue
        path = Path(local)
        paths[name] = path
        print(f"    {path} ({path.stat().st_size / 1e6:.2f} MB)")
    return paths


def print_resolution(paths: dict[str, Path | None]) -> None:
    print("cameras:")
    decoder_note = None
    for filename, label in CAMERAS:
        path = paths.get(filename)
        if path is None:
            print(f"  {label}: file not downloaded")
            continue
        decoded = probe_hevc(path)
        if decoded is None:
            decoder_note = decoder_install_message()
            print(f"  {label}: could not decode {filename}")
        else:
            width, height, codec, how = decoded
            print(f"  {label}: {width}x{height} codec={codec} via {how}")
        logged = logged_resolution(paths.get("frame_info.safetensors"), filename)
        if logged is not None:
            print(f"    frame_info.safetensors records {logged[0]}x{logged[1]} ({logged[2]} frames)")
    if decoder_note:
        print(decoder_note)


def decoder_install_message() -> str:
    return (
        "  HEVC decoder unavailable, so resolution was not read from the bitstream.\n"
        "  Install ffmpeg so `ffprobe` is on PATH, then rerun:\n"
        "    Ubuntu/Debian: sudo apt-get install -y ffmpeg\n"
        "    macOS:         brew install ffmpeg\n"
        "  Or install the optional PyAV decoder: pip install av\n"
        "  Safetensors and rlog inspection still run."
    )


def probe_hevc(path: Path) -> tuple[int, int, str, str] | None:
    """Return width, height, codec, and which decoder produced them."""
    if shutil.which("ffprobe"):
        found = _probe_ffprobe(path)
        if found is not None:
            return found
    if shutil.which("ffmpeg"):
        found = _probe_ffmpeg(path)
        if found is not None:
            return found
    return _probe_pyav(path)


def _probe_ffprobe(path: Path) -> tuple[int, int, str, str] | None:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-probesize", "5000000",
        "-analyzeduration", "5000000",
        "-f", "hevc",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,codec_name",
        "-of", "json",
        "-i", str(path),
    ]
    try:
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"    ffprobe failed: {exc}")
        return None
    if proc.returncode != 0:
        print(f"    ffprobe exit {proc.returncode}: {proc.stderr.strip()[:400]}")
        return None
    try:
        payload = json.loads(proc.stdout or "{}")
        stream = payload["streams"][0]
        width = int(stream.get("width") or 0)
        height = int(stream.get("height") or 0)
        codec = str(stream.get("codec_name") or "hevc")
    except (KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError):
        return None
    if width <= 0 or height <= 0:
        return None
    return width, height, codec, "ffprobe"


def _probe_ffmpeg(path: Path) -> tuple[int, int, str, str] | None:
    import re

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-probesize", "5000000",
        "-analyzeduration", "5000000",
        "-f", "hevc",
        "-i", str(path),
        "-frames:v", "1",
        "-f", "null", "-",
    ]
    try:
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=180)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"    ffmpeg failed: {exc}")
        return None
    match = re.search(r"Video:\s*(\w+).*?(\d{2,5})x(\d{2,5})", proc.stderr)
    if not match:
        return None
    codec, width, height = match.group(1), int(match.group(2)), int(match.group(3))
    if width <= 0 or height <= 0:
        return None
    return width, height, codec, "ffmpeg"


def _probe_pyav(path: Path) -> tuple[int, int, str, str] | None:
    try:
        import av
    except ImportError:
        return None
    try:
        container = av.open(str(path), format="hevc")
        stream = container.streams.video[0]
        width, height = int(stream.width or 0), int(stream.height or 0)
        codec = stream.codec_context.name or "hevc"
        if width <= 0 or height <= 0:
            for frame in container.decode(stream):
                width, height = int(frame.width), int(frame.height)
                break
        container.close()
    except Exception as exc:
        print(f"    PyAV failed: {type(exc).__name__}: {exc}")
        return None
    if width <= 0 or height <= 0:
        return None
    return width, height, codec, "PyAV"


def logged_resolution(frame_info: Path | None, camera_file: str) -> tuple[int, int, int] | None:
    if frame_info is None:
        return None
    stem = camera_file.split(".", 1)[0]
    try:
        from safetensors.numpy import load_file

        tensors = load_file(str(frame_info))
        width = int(np.asarray(tensors[f"{stem}/width"]).reshape(-1)[0])
        height = int(np.asarray(tensors[f"{stem}/height"]).reshape(-1)[0])
        count = int(np.asarray(tensors[f"{stem}/frame_count"]).reshape(-1)[0])
    except Exception:
        return None
    return width, height, count


def safetensors_header(path: Path) -> dict:
    with path.open("rb") as handle:
        header_size = struct.unpack("<Q", handle.read(8))[0]
        return json.loads(handle.read(header_size))


def print_safetensors(paths: dict[str, Path | None]) -> dict[str, np.ndarray] | None:
    localizer = paths.get("localizer.safetensors")
    print("localizer.safetensors:")
    if localizer is None:
        print("  missing, so speed and yaw rate cannot be computed")
        return None
    header = safetensors_header(localizer)
    metadata = header.get("__metadata__") or {}
    if metadata:
        print("  metadata:", ", ".join(f"{key}={value}" for key, value in metadata.items()))
    for key, info in header.items():
        if key == "__metadata__":
            continue
        print(f"  {key}: dtype={info.get('dtype')} shape={info.get('shape')}")
    print("  ground truth columns: ECEF position states[:, :3], ECEF velocity states[:, 7:10]")
    print("  states[:, 3:7] is a unit quaternion (orientation); it is not used for yaw rate")

    from safetensors.numpy import load_file

    tensors = load_file(str(localizer))
    frame_info = paths.get("frame_info.safetensors")
    if frame_info is not None:
        print("frame_info.safetensors:")
        info_header = safetensors_header(frame_info)
        info_meta = info_header.get("__metadata__") or {}
        if info_meta:
            print("  metadata keys:", ", ".join(info_meta.keys()))
        for key, info in info_header.items():
            if key == "__metadata__":
                continue
            print(f"  {key}: dtype={info.get('dtype')} shape={info.get('shape')}")
    return tensors


def print_rlog(paths: dict[str, Path | None]) -> None:
    path = next((paths[name] for name in RLOG_CANDIDATES if paths.get(name)), None)
    print("rlog:")
    if path is None:
        print("  no rlog, rlog.zst, or rlog.bz2 in this segment")
        return
    try:
        payload = decompress_rlog(path)
    except Exception as exc:
        print(f"  could not decompress {path.name}: {type(exc).__name__}: {exc}")
        return
    print(f"  file {path.name}: compressed {path.stat().st_size} bytes, decompressed {len(payload)} bytes")
    try:
        counts, broken = rlog_message_counts(payload)
    except Exception as exc:
        print(f"  could not parse capnp messages: {type(exc).__name__}: {exc}")
        print("  The vendored schema is scripts/cereal/log.capnp (openpilot cereal).")
        print("  Install the pinned decoder with: pip install pycapnp==2.0.0 zstandard==0.23.0")
        return
    total = sum(counts.values())
    print(f"  {total} messages, {len(counts)} types" + (f", {broken} unreadable" if broken else ""))
    for name, count in counts.most_common():
        print(f"    {count:6d}  {name}")


def decompress_rlog(path: Path) -> bytes:
    data = path.read_bytes()
    if path.suffix == ".zst" or data.startswith(b"\x28\xb5\x2f\xfd"):
        import zstandard as zstd

        with zstd.ZstdDecompressor().stream_reader(data) as reader:
            return reader.read()
    if path.suffix == ".bz2" or data.startswith(b"BZh"):
        import bz2

        return bz2.decompress(data)
    return data


def load_event_schema():
    global _EVENT_SCHEMA
    if _EVENT_SCHEMA is None:
        import capnp

        capnp.remove_import_hook()
        _EVENT_SCHEMA = capnp.load(str(SCHEMA_DIR / "log.capnp"), imports=[str(SCHEMA_DIR)])
    return _EVENT_SCHEMA


def rlog_message_counts(payload: bytes) -> tuple[Counter, int]:
    import capnp

    schema = load_event_schema()
    counts: Counter = Counter()
    broken = 0
    try:
        events = schema.Event.read_multiple_bytes(payload)
        for event in events:
            try:
                counts[event.which()] += 1
            except capnp.KjException:
                broken += 1
    except capnp.KjException:
        broken += 1
    return counts, broken


def ecef_to_geodetic(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bowring's method. Returns latitude and longitude in radians."""
    longitude = np.arctan2(y, x)
    p = np.hypot(x, y)
    theta = np.arctan2(z * _A, p * _B)
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)
    latitude = np.arctan2(z + _EP2 * _B * sin_theta**3, p - _E2 * _A * cos_theta**3)
    return latitude, longitude


def ecef_velocity_to_enu(latitude: np.ndarray, longitude: np.ndarray, velocity: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sin_lat, cos_lat = np.sin(latitude), np.cos(latitude)
    sin_lon, cos_lon = np.sin(longitude), np.cos(longitude)
    vx, vy, vz = velocity[:, 0], velocity[:, 1], velocity[:, 2]
    east = -sin_lon * vx + cos_lon * vy
    north = -sin_lat * cos_lon * vx - sin_lat * sin_lon * vy + cos_lat * vz
    up = cos_lat * cos_lon * vx + cos_lat * sin_lon * vy + sin_lat * vz
    return east, north, up


def ground_truth_series(tensors: dict[str, np.ndarray]) -> dict[str, np.ndarray | float] | None:
    if "states" not in tensors or "t" not in tensors:
        print("  localizer is missing states or t, so speed and yaw rate were not computed")
        return None
    states = np.asarray(tensors["states"], dtype=np.float64)
    times = np.asarray(tensors["t"], dtype=np.float64)
    if states.ndim != 2 or states.shape[1] < 10 or times.shape[0] != states.shape[0]:
        print(f"  unexpected localizer layout states={states.shape} t={times.shape}")
        return None
    order = np.argsort(times)
    states = states[order]
    times = times[order]
    keep = np.ones(times.shape[0], dtype=bool)
    keep[1:] = np.diff(times) > 0
    states = states[keep]
    times = times[keep]
    if times.shape[0] < 3:
        print("  not enough localizer samples")
        return None

    velocity = states[:, 7:10]
    speed = np.linalg.norm(velocity, axis=1)
    latitude, longitude = ecef_to_geodetic(states[:, 0], states[:, 1], states[:, 2])
    east, north, _up = ecef_velocity_to_enu(latitude, longitude, velocity)
    horizontal_speed = np.hypot(east, north)
    # Course is clockwise from north: atan2(east, north).
    course = np.unwrap(np.arctan2(east, north))
    yaw_rate = np.gradient(course, times)
    moving = horizontal_speed >= MIN_HORIZONTAL_SPEED_MPS
    yaw_rate_moving = yaw_rate[moving]
    return {
        "t": times - times[0],
        "t_abs": times,
        "speed": speed,
        "yaw_rate": np.where(moving, yaw_rate, np.nan),
        "mean_speed": float(np.mean(speed)),
        "median_speed": float(np.median(speed)),
        "mean_yaw_rate": float(np.mean(yaw_rate_moving)) if yaw_rate_moving.size else float("nan"),
        "mean_abs_yaw_rate": float(np.mean(np.abs(yaw_rate_moving))) if yaw_rate_moving.size else float("nan"),
        "yaw_samples": int(yaw_rate_moving.size),
        "samples": int(times.shape[0]),
        "duration": float(times[-1] - times[0]),
    }


def summarize_and_plot(segment_id: str, tensors: dict[str, np.ndarray] | None, plot_dir: Path) -> None:
    print("ground truth:")
    if tensors is None:
        print("  skipped (no localizer)")
        return
    series = ground_truth_series(tensors)
    if series is None:
        return
    print(
        f"  speed m/s: mean {series['mean_speed']:.3f}  median {series['median_speed']:.3f}"
        f"  ({series['samples']} samples, {series['duration']:.2f} s)"
    )
    if series["yaw_samples"]:
        mean_yaw = float(series["mean_yaw_rate"])
        mean_abs = float(series["mean_abs_yaw_rate"])
        print(
            f"  yaw rate rad/s: mean {mean_yaw:.4f} ({np.degrees(mean_yaw):.2f} deg/s),"
            f" mean absolute {mean_abs:.4f} ({np.degrees(mean_abs):.2f} deg/s),"
            f" over {series['yaw_samples']} samples with horizontal speed >= {MIN_HORIZONTAL_SPEED_MPS:.1f} m/s"
        )
    else:
        print(f"  yaw rate: no samples at or above {MIN_HORIZONTAL_SPEED_MPS:.1f} m/s")
    print("  yaw rate = d/dt of course atan2(v_east, v_north); ECEF velocity rotated into the local ENU frame using states[:, :3]")
    table_path = write_localizer_yaw_csv(segment_id, series, plot_dir.parent / "tables")
    print(f"  yaw table: {table_path}")

    try:
        plot_path = plot_series(segment_id, series, plot_dir)
    except Exception as exc:
        print(f"  plot failed: {type(exc).__name__}: {exc}")
        print("  Install matplotlib to plot: pip install matplotlib==3.10.3")
        return
    print(f"  plot: {plot_path}")


def write_localizer_yaw_csv(segment_id: str, series: dict, table_dir: Path) -> Path:
    """Ground-truth rows only. Camera frame index and the estimate are empty."""
    rows = []
    for timestamp, yaw_rate, speed in zip(series["t_abs"], series["yaw_rate"], series["speed"]):
        rows.append({
            "segment_id": segment_id,
            "frame_index": "",
            "timestamp_s": float(timestamp),
            "yaw_rate_est": "",
            "yaw_rate_gt": float(yaw_rate),
            "speed_est": "",
            "speed_gt": float(speed),
        })
    return write_yaw_csv(table_dir / f"{segment_id}_localizer_gt.csv", rows)


def plot_series(segment_id: str, series: dict, plot_dir: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times = series["t"]
    figure, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, constrained_layout=True)
    axes[0].plot(times, series["speed"], color="#1f4e79", linewidth=1.0)
    axes[0].set_ylabel("speed (m/s)")
    axes[0].set_title(f"{segment_id} localizer ground truth")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(times, series["yaw_rate"], color="#b85c38", linewidth=1.0)
    axes[1].set_ylabel("yaw rate (rad/s)")
    axes[1].set_xlabel(
        "time from segment start (s)\n"
        f"course from horizontal velocity; hidden below {MIN_HORIZONTAL_SPEED_MPS:.0f} m/s"
    )
    axes[1].grid(True, alpha=0.3)
    figure.suptitle("Dataset ground truth only (not a model prediction)", fontsize=11)

    plot_path = plot_dir / f"{segment_id}_speed_yaw.png"
    figure.savefig(plot_path, dpi=120)
    plt.close(figure)
    return plot_path


if __name__ == "__main__":
    sys.exit(main())
