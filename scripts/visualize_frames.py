#!/usr/bin/env python3
"""Draw the classical yaw and speed tracks for a few report frames.

The pictures are for the writeup and the slides. They do not estimate
anything new. Yaw arrows are the KLT correspondences ``classical_yaw.py``
fits an essential matrix to. Speed arrows are the road tracks
``classical_speed.py`` keeps or rejects. Both call those scripts' own
functions, including the same Lucas-Kanade settings, the forward-backward
check, and RANSAC.

The yaw CSV stores each rate at the center of a four-frame window. The
figure for frame t draws tracks from frame t-2 to frame t+2, on the image
the corners were detected in. Speed is a consecutive-frame flow, so the
figure for frame t draws tracks from t to t+1 on frame t. The numbers in
the caption are read from the committed CSVs. Yaw there is rad/s and is
shown here in deg/s. Speed is m/s. A VGGT cell that is empty in
``results/vggt/<id>_vggt.csv`` is left blank.

The script checks that this replay, after the same median filter, still
matches the committed estimate at each drawn frame. It does not rewrite
those CSVs.

From the repository root, after the usual setup (ffmpeg and
``requirements.txt``):

    python scripts/visualize_frames.py

Video is downloaded the same way as the classical scripts, into
``data/comma5k/``, and is not committed. PNGs go to ``results/figures/``.
"""

from __future__ import annotations

import csv
import shutil
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from classical_speed import (
    MAX_FORWARD_M,
    MAX_LATERAL_M,
    MEDIAN_WINDOW,
    MIN_FORWARD_M,
    median_smooth,
    road_mask,
    speed_pair_tracks,
    vanishing_point,
    yaw_angle,
)
from classical_yaw import (
    BASELINE_FRAMES,
    HOOD_FRACTION,
    SKY_FRACTION,
    camera_matrix,
    download_needed,
    feature_mask,
    iter_gray_frames,
    lucas_kanade_params,
    read_exact,
    yaw_pair_tracks,
)

REPO = Path(__file__).resolve().parents[1]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# CSV frame_index values. Yaw rates live at the center of the 4-frame window.
YAW_FRAMES = (
    ("0015e2f94f91f4ea43daf124f05fe861", 901, "success"),
    ("001fe1e53f1d0bb6652b01e10fe33513", 607, "failure"),
    ("001fe1e53f1d0bb6652b01e10fe33513", 176, "failure"),
)
SPEED_FRAMES = (
    ("002c388a95dba92f8a990e0cf5d259ea", 546, "success"),
    ("002c388a95dba92f8a990e0cf5d259ea", 773, "failure"),
)
# Frame 607 is the failure the slide can read: most tracks fail the
# forward-backward check and the arrows disagree. Frame 176 is the larger
# numeric miss and is saved on its own.
YAW_COMPOSITE = (
    ("0015e2f94f91f4ea43daf124f05fe861", 901),
    ("001fe1e53f1d0bb6652b01e10fe33513", 607),
)
SPEED_COMPOSITE = (
    ("002c388a95dba92f8a990e0cf5d259ea", 546),
    ("002c388a95dba92f8a990e0cf5d259ea", 773),
)

RAD_TO_DEG = 180.0 / np.pi
YAW_COLOR = {
    "inlier": (60, 210, 40),
    "outlier": (45, 45, 230),
    "dropped": (155, 155, 155),
}
SPEED_COLOR = {
    "kept": (60, 210, 40),
    "rejected": (45, 45, 230),
    "dropped": (155, 155, 155),
    "band": (0, 210, 255),
    "vp": (255, 0, 255),
}
ACCENT = {"success": (46, 150, 58), "failure": (40, 40, 200)}


def main() -> int:
    if shutil.which("ffmpeg") is None:
        print("ffmpeg is required to decode fcamera.hevc.")
        print("  Ubuntu/Debian: sudo apt-get install -y ffmpeg")
        print("  macOS:         brew install ffmpeg")
        return 1

    data_dir = REPO / "data" / "comma5k"
    results = REPO / "results"
    figure_dir = results / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    yaw_figures = []
    singles = []
    for segment_id in dict.fromkeys(segment for segment, _frame, _role in YAW_FRAMES):
        frames = [(frame, role) for segment, frame, role in YAW_FRAMES if segment == segment_id]
        collected = collect_yaw(segment_id, frames, data_dir, results)
        yaw_figures.extend(collected)
        singles.extend(save_singles(collected, figure_dir))
    speed_figures = []
    for segment_id in dict.fromkeys(segment for segment, _frame, _role in SPEED_FRAMES):
        frames = [(frame, role) for segment, frame, role in SPEED_FRAMES if segment == segment_id]
        collected = collect_speed(segment_id, frames, data_dir, results)
        speed_figures.extend(collected)
        singles.extend(save_singles(collected, figure_dir))

    yaw_pair = collect_pair_order(yaw_figures, YAW_COMPOSITE)
    speed_pair = collect_pair_order(speed_figures, SPEED_COMPOSITE)
    yaw_slide = compose_pair(
        yaw_pair,
        "Yaw success vs failure",
        pair_subtitle(yaw_pair) + ". Frame 176 is saved on its own.",
    )
    speed_slide = compose_pair(
        speed_pair,
        "Speed success vs failure",
        pair_subtitle(speed_pair) + ". Same segment.",
    )
    yaw_path = figure_dir / "yaw_success_vs_failure.png"
    speed_path = figure_dir / "speed_success_vs_failure.png"
    write_png(yaw_slide, yaw_path)
    write_png(speed_slide, speed_path)
    print(f"  wrote {yaw_path.relative_to(REPO)}")
    print(f"  wrote {speed_path.relative_to(REPO)}")
    print("\nTrack counts")
    for figure, _path in singles:
        print(count_line(figure))
    return 0


def save_singles(figures: list[dict], figure_dir: Path) -> list[tuple[dict, Path]]:
    saved = []
    for figure in figures:
        image = render_figure(figure, 1920)
        path = figure_dir / single_name(figure)
        write_png(image, path)
        saved.append((figure, path))
        print(count_line(figure))
        print(f"  wrote {path.relative_to(REPO)}")
    return saved


def collect_yaw(segment_id: str, frames: list[tuple[int, str]], data_dir: Path, results: Path) -> list[dict]:
    targets = {frame: role for frame, role in frames}
    bundle = load_bundle(segment_id, data_dir, results, "classical_yaw")
    intrinsics = bundle["intrinsics"]
    frame_t = bundle["frame_t"]
    rpy = bundle["rpy_yaw"]
    width = intrinsics["track_width"]
    height = intrinsics["track_height"]
    print(f"\n======== yaw {segment_id[:6]} frames {sorted(targets)} ========")
    print(f"  tracking at {width}x{height}, replaying KLT from the start of the segment")

    cv2.setRNGSeed(0)
    mask = feature_mask(height, width)
    lk = lucas_kanade_params()
    buffered: deque[np.ndarray] = deque(maxlen=BASELINE_FRAMES + 1)
    colors: deque[np.ndarray] = deque(maxlen=BASELINE_FRAMES + 1)
    window_rate = np.full(frame_t.shape[0], np.nan)
    captured = {}
    decoded = 0
    color_stream = iter_bgr_frames(bundle["video"], bundle["width"], bundle["height"])
    try:
        for gray in iter_gray_frames(bundle["video"], width, height):
            if decoded >= frame_t.shape[0]:
                break
            color = next(color_stream)
            buffered.append(gray)
            colors.append(color)
            decoded += 1
            if len(buffered) < BASELINE_FRAMES + 1:
                continue
            start = decoded - 1 - BASELINE_FRAMES
            dt = float(frame_t[start + BASELINE_FRAMES] - frame_t[start])
            tracks = yaw_pair_tracks(buffered[0], buffered[-1], intrinsics["track_k"], dt, rpy, mask, lk)
            if tracks["yaw"] is not None:
                window_rate[start] = tracks["yaw"]
            center = start + BASELINE_FRAMES // 2
            if center in targets:
                captured[center] = {
                    "image": colors[0].copy(),
                    "tracks": tracks,
                    "start": start,
                    "role": targets[center],
                }
            if decoded % 200 == 0:
                print(f"  tracked through frame {decoded - 1}")
    finally:
        color_stream.close()

    centered = center_yaw(window_rate)
    smoothed = median_smooth(centered, MEDIAN_WINDOW)
    figures = []
    for frame, role in frames:
        if frame not in captured:
            raise SystemExit(f"yaw frame {frame} was not captured in {segment_id}")
        assert_matches_csv(bundle["classical"][frame]["yaw_rate_est"], smoothed[frame], 8, f"yaw {segment_id[:6]} frame {frame}")
        item = captured[frame]
        figures.append(yaw_figure(bundle, frame, role, item))
    return figures


def collect_speed(segment_id: str, frames: list[tuple[int, str]], data_dir: Path, results: Path) -> list[dict]:
    targets = {frame: role for frame, role in frames}
    bundle = load_bundle(segment_id, data_dir, results, "classical_speed")
    intrinsics = bundle["intrinsics"]
    frame_t = bundle["frame_t"]
    rpy = bundle["rpy_speed"]
    width = intrinsics["track_width"]
    height = intrinsics["track_height"]
    k = intrinsics["track_k"]
    print(f"\n======== speed {segment_id[:6]} frames {sorted(targets)} ========")

    broad = feature_mask(height, width)
    road = road_mask(width, height, k, rpy)
    vp = vanishing_point(k, rpy)
    print(
        f"  road mask {int((road > 0).sum())} px, vanishing point ({vp[0]:.0f}, {vp[1]:.0f}), "
        f"band {MIN_FORWARD_M:.0f}-{MAX_FORWARD_M:.0f} m"
    )
    cv2.setRNGSeed(0)
    lk = lucas_kanade_params()
    window_speed = np.full(frame_t.shape[0], np.nan)
    captured = {}
    previous = None
    previous_color = None
    previous_index = None
    decoded = 0
    color_stream = iter_bgr_frames(bundle["video"], bundle["width"], bundle["height"])
    try:
        for gray in iter_gray_frames(bundle["video"], width, height):
            if decoded >= frame_t.shape[0]:
                break
            color = next(color_stream)
            if previous is not None and previous_index is not None:
                dt = float(frame_t[decoded] - frame_t[previous_index])
                if 0.02 <= dt <= 0.12:
                    psi = yaw_angle(previous, gray, k, broad, lk, dt, rpy)
                    detail = speed_pair_tracks(previous, gray, road, k, rpy, dt, vp, psi, lk)
                    if detail["speed"] is not None:
                        window_speed[previous_index] = detail["speed"]
                    if previous_index in targets:
                        captured[previous_index] = {
                            "image": previous_color.copy(),
                            "tracks": detail,
                            "role": targets[previous_index],
                        }
            previous = gray
            previous_color = color
            previous_index = decoded
            decoded += 1
            if decoded % 200 == 0:
                print(f"  tracked {decoded} / {frame_t.shape[0]} frames")
    finally:
        color_stream.close()

    smoothed = median_smooth(window_speed, MEDIAN_WINDOW)
    figures = []
    for frame, role in frames:
        if frame not in captured:
            raise SystemExit(f"speed frame {frame} was not captured in {segment_id}")
        assert_matches_csv(bundle["classical"][frame]["speed_est"], smoothed[frame], 4, f"speed {segment_id[:6]} frame {frame}")
        figures.append(speed_figure(bundle, frame, role, captured[frame], road, vp))
    return figures


def yaw_figure(bundle: dict, frame: int, role: str, item: dict) -> dict:
    tracks = item["tracks"]
    start = item["start"]
    n_tracks = int(tracks["n_tracks"])
    n_inliers = int(tracks["n_inliers"])
    return {
        "kind": "yaw",
        "segment_id": bundle["segment_id"],
        "frame_index": frame,
        "role": role,
        "image": item["image"],
        "track_width": bundle["intrinsics"]["track_width"],
        "track_height": bundle["intrinsics"]["track_height"],
        "tracks": tracks,
        "n_tracks": n_tracks,
        "n_inliers": n_inliers,
        "n_detected": int(tracks["n_detected"]),
        "n_dropped": int(tracks["n_detected"]) - n_tracks,
        "n_outliers": n_tracks - n_inliers,
        "n_pose_inliers": int(tracks["n_pose_inliers"]),
        "lines": caption_lines(
            bundle,
            frame,
            role,
            "yaw",
            f"KLT {start} → {start + BASELINE_FRAMES}",
            n_tracks,
            n_inliers,
        ),
        "legend": "green RANSAC inlier    red outlier    gray forward-backward drop    blue shade sky and hood",
    }


def speed_figure(bundle: dict, frame: int, role: str, item: dict, road: np.ndarray, vp: np.ndarray) -> dict:
    tracks = item["tracks"]
    tracked = tracks["tracked"]
    kept = tracks["kept"]
    n_tracks = 0 if tracked is None else int(tracked.sum())
    n_inliers = 0 if kept is None else int(kept.sum())
    kinds = tracks["kinds"]
    n_corners = 0 if kinds is None else int((kinds == 0).sum())
    n_lane = 0 if kinds is None else int((kinds == 1).sum())
    n_detected = 0 if kinds is None else int(kinds.shape[0])
    return {
        "kind": "speed",
        "segment_id": bundle["segment_id"],
        "frame_index": frame,
        "role": role,
        "image": item["image"],
        "track_width": bundle["intrinsics"]["track_width"],
        "track_height": bundle["intrinsics"]["track_height"],
        "tracks": tracks,
        "road": road,
        "vp": vp,
        "n_tracks": n_tracks,
        "n_inliers": n_inliers,
        "n_detected": n_detected,
        "n_corners": n_corners,
        "n_lane": n_lane,
        "n_dropped": n_detected - n_tracks,
        "lines": caption_lines(
            bundle,
            frame,
            role,
            "speed",
            f"flow {frame} → {frame + 1}",
            n_tracks,
            n_inliers,
        ),
        "legend": "green kept    red rejected    gray dropped    circle corner    diamond lane paint    yellow 6–20 m    magenta VP",
    }


def format_yaw(cell: str) -> str:
    if cell is None or str(cell).strip() == "":
        return ""
    return f"{float(cell) * float(RAD_TO_DEG):.2f} deg/s"


def format_speed(cell: str) -> str:
    if cell is None or str(cell).strip() == "":
        return ""
    return f"{float(cell):.2f} m/s"


def caption_lines(bundle: dict, frame: int, role: str, kind: str, window: str, n_tracks: int, n_inliers: int) -> list[str]:
    row = bundle["classical"][frame]
    vggt = bundle["vggt"].get(frame, {})
    t0 = float(bundle["classical"][0]["timestamp_s"])
    timestamp = float(row["timestamp_s"]) - t0
    if kind == "yaw":
        truth = format_yaw(row["yaw_rate_gt"])
        estimate = format_yaw(row["yaw_rate_est"])
        other = format_yaw(vggt.get("yaw_rate_est", ""))
        unit_note = "deg/s"
    else:
        truth = format_speed(row["speed_gt"])
        estimate = format_speed(row["speed_est"])
        other = format_speed(vggt.get("speed_est", ""))
        unit_note = "m/s"
    del unit_note
    vggt_text = f"VGGT {other}" if other else "VGGT"
    return [
        f"{bundle['segment_id'][:6]}    frame {frame}    {timestamp:.2f} s    {role}",
        window,
        f"GT {truth}    classical {estimate}    {vggt_text}",
        f"tracks {n_tracks}    inliers {n_inliers}",
        bundle["segment_id"],
    ]


def render_figure(figure: dict, width: int) -> np.ndarray:
    track_w = figure["track_width"]
    track_h = figure["track_height"]
    disp_w = width
    disp_h = int(round(track_w and width * track_h / track_w))
    image = resize_bgr(figure["image"], disp_w, disp_h)
    if figure["kind"] == "yaw":
        draw_yaw(image, figure, disp_w, disp_h)
    else:
        draw_speed(image, figure, disp_w, disp_h)
    lines = list(figure["lines"])
    lines.append(figure["legend"])
    return add_caption(image, lines, ACCENT[figure["role"]])


def draw_yaw(image: np.ndarray, figure: dict, disp_w: int, disp_h: int) -> None:
    track_h = figure["track_height"]
    top = int(round(int(track_h * SKY_FRACTION) * disp_h / track_h))
    bottom = int(round(int(track_h * (1.0 - HOOD_FRACTION)) * disp_h / track_h))
    shade_band(image, top, (190, 110, 40))
    shade_band(image, None, (190, 110, 40), bottom)
    edge = (255, 210, 80)
    cv2.line(image, (0, top), (disp_w, top), edge, max(2, disp_w // 640), cv2.LINE_AA)
    cv2.line(image, (0, bottom), (disp_w, bottom), edge, max(2, disp_w // 640), cv2.LINE_AA)

    tracks = figure["tracks"]
    corners = tracks["corners"]
    if corners is None:
        return
    forward = tracks["forward"]
    fb_ok = tracks["fb_ok"]
    forward_ok = tracks["forward_ok"]
    inlier = tracks["inlier"]
    sx = disp_w / figure["track_width"]
    sy = disp_h / track_h
    thickness = max(2, disp_w // 420)
    order = []
    for index in range(corners.shape[0]):
        if fb_ok is not None and fb_ok[index]:
            kind = "inlier" if inlier is not None and inlier[index] else "outlier"
        else:
            kind = "dropped"
        order.append(({"dropped": 0, "outlier": 1, "inlier": 2}[kind], index, kind))
    for _rank, index, kind in sorted(order):
        start = corners[index] * (sx, sy)
        end = None
        if forward is not None and forward_ok is not None and forward_ok[index] and np.isfinite(forward[index]).all():
            end = forward[index] * (sx, sy)
        draw_arrow(image, start, end, YAW_COLOR[kind], thickness if kind != "dropped" else max(1, thickness - 1))


def draw_speed(image: np.ndarray, figure: dict, disp_w: int, disp_h: int) -> None:
    sx = disp_w / figure["track_width"]
    sy = disp_h / figure["track_height"]
    contours = scale_contours(figure["road"], sx, sy)
    if contours:
        tint = image.copy()
        cv2.drawContours(tint, contours, -1, SPEED_COLOR["band"], thickness=-1)
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, contours, -1, 255, thickness=-1)
        blended = cv2.addWeighted(tint, 0.22, image, 0.78, 0)
        image[mask > 0] = blended[mask > 0]
        cv2.drawContours(image, contours, -1, SPEED_COLOR["band"], thickness=max(2, disp_w // 380), lineType=cv2.LINE_AA)

    tracks = figure["tracks"]
    points = tracks["points"]
    thickness = max(2, disp_w // 420)
    radius = max(3, disp_w // 320)
    if points is not None:
        kinds = tracks["kinds"]
        forward = tracks["forward"]
        tracked = tracks["tracked"]
        kept = tracks["kept"]
        rank = []
        for index in range(points.shape[0]):
            if tracked is not None and tracked[index] and kept is not None and kept[index]:
                kind = "kept"
            elif tracked is not None and tracked[index]:
                kind = "rejected"
            else:
                kind = "dropped"
            rank.append(({"dropped": 0, "rejected": 1, "kept": 2}[kind], index, kind))
        for _order, index, kind in sorted(rank):
            start = points[index] * (sx, sy)
            end = None
            if kind != "dropped" and forward is not None and np.isfinite(forward[index]).all():
                end = forward[index] * (sx, sy)
            draw_arrow(image, start, end, SPEED_COLOR[kind], thickness if kind != "dropped" else max(1, thickness - 1))
            draw_point_marker(image, start, int(kinds[index]), SPEED_COLOR[kind], radius)

    vp = figure["vp"] * (sx, sy)
    draw_vanishing_point(image, vp, max(10, disp_w // 90))


def collect_pair_order(figures: list[dict], wanted: tuple[tuple[str, int], ...]) -> list[dict]:
    by_key = {(figure["segment_id"], figure["frame_index"]): figure for figure in figures}
    return [by_key[key] for key in wanted]


def pair_subtitle(figures: list[dict]) -> str:
    parts = [f"{figure['role']} {figure['segment_id'][:6]} frame {figure['frame_index']}" for figure in figures]
    return " vs ".join(parts)


def compose_pair(figures: list[dict], title: str, subtitle: str) -> np.ndarray:
    canvas_w, canvas_h = 2560, 1440
    margin = 36
    gap = 28
    panel_w = (canvas_w - 2 * margin - gap) // 2
    panels = [render_figure(figure, panel_w) for figure in figures]
    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = font(46, bold=True)
    sub_font = font(24, bold=False)
    draw.text((margin, 24), title, fill=(20, 20, 20), font=title_font)
    draw.text((margin, 80), subtitle, fill=(60, 60, 60), font=sub_font)
    top = 130
    slot_h = canvas_h - top - margin
    x = margin
    for panel in panels:
        fitted = fit_panel(panel, panel_w, slot_h)
        y = top + (slot_h - fitted.shape[0]) // 2
        paste(canvas, fitted, x, y)
        x += panel_w + gap
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def fit_panel(image: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(max_w / width, max_h / height, 1.0)
    if scale >= 0.999:
        return image
    return cv2.resize(image, (int(round(width * scale)), int(round(height * scale))), interpolation=cv2.INTER_AREA)


def paste(canvas: Image.Image, bgr: np.ndarray, x: int, y: int) -> None:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    canvas.paste(Image.fromarray(rgb), (x, y))


def add_caption(image: np.ndarray, lines: list[str], accent: tuple[int, int, int]) -> np.ndarray:
    width = image.shape[1]
    sizes = (max(20, width // 42), max(18, width // 48), max(18, width // 48), max(18, width // 50), max(14, width // 68), max(14, width // 62))
    bolds = (True, False, True, True, False, False)
    colors = ((20, 20, 20), (40, 40, 40), (20, 20, 20), (20, 20, 20), (80, 80, 80), (50, 50, 50))
    pad = max(12, width // 100)
    line_gap = max(8, width // 180)
    prepared = []
    text_width = width - 2 * pad - 16
    for text, size, bold, color in zip(lines, sizes, bolds, colors):
        face = fit_font(text, text_width, size, bold)
        ascent, descent = face.getmetrics()
        prepared.append((text, face, color, ascent + descent + line_gap))
    bar_h = pad + sum(step for _text, _face, _color, step in prepared) + pad
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    canvas = Image.new("RGB", (width, rgb.shape[0] + bar_h), "white")
    canvas.paste(Image.fromarray(rgb), (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.line((0, rgb.shape[0], width, rgb.shape[0]), fill=(210, 210, 210), width=2)
    draw.rectangle((0, rgb.shape[0], 12, canvas.size[1]), fill=bgr_to_rgb(accent))
    y = rgb.shape[0] + pad
    for text, face, color, step in prepared:
        draw.text((pad + 16, y), text, fill=color, font=face, anchor="lt")
        y += step
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def load_bundle(segment_id: str, data_dir: Path, results: Path, classical_dir: str) -> dict:
    from safetensors.numpy import load_file

    paths = download_needed(segment_id, data_dir)
    video = paths.get("fcamera.hevc")
    if video is None or paths.get("frame_info.safetensors") is None or paths.get("localizer.safetensors") is None:
        raise SystemExit(f"missing fcamera, frame_info, or localizer for {segment_id}")
    frame_info = load_file(str(paths["frame_info.safetensors"]))
    localizer = load_file(str(paths["localizer.safetensors"]))
    width = int(np.asarray(frame_info["fcamera/width"]).reshape(-1)[0])
    height = int(np.asarray(frame_info["fcamera/height"]).reshape(-1)[0])
    raw_rpy = np.asarray(localizer["rpy"], dtype=np.float64) if "rpy" in localizer else np.zeros(3)
    rpy_speed = raw_rpy.reshape(-1) if "rpy" in localizer else np.zeros(3)
    if rpy_speed.shape[0] != 3:
        rpy_speed = np.zeros(3)
    return {
        "segment_id": segment_id,
        "video": video,
        "width": width,
        "height": height,
        "frame_t": np.asarray(frame_info["fcamera/t"], dtype=np.float64),
        "intrinsics": camera_matrix(width, height),
        "rpy_yaw": raw_rpy,
        "rpy_speed": rpy_speed,
        "classical": read_csv(results / classical_dir / f"{segment_id}_{classical_dir}.csv"),
        "vggt": read_csv(results / "vggt" / f"{segment_id}_vggt.csv"),
    }


def read_csv(path: Path) -> dict[int, dict]:
    rows = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            rows[int(row["frame_index"])] = row
    return rows


def center_yaw(window_rate: np.ndarray) -> np.ndarray:
    """Match the index shift in ``classical_yaw.estimate_yaw_rates``."""
    centered = np.full(window_rate.shape, np.nan)
    half = BASELINE_FRAMES // 2
    for start, value in enumerate(window_rate):
        center = start + half
        if center < window_rate.shape[0] and np.isfinite(value):
            centered[center] = value
    return centered


def assert_matches_csv(cell: str, value: float, decimals: int, label: str) -> None:
    got = "" if not np.isfinite(value) else f"{float(value):.{decimals}f}"
    if got != cell:
        raise SystemExit(f"{label} replay {got or 'empty'} does not match the committed CSV {cell or 'empty'}")
    print(f"  {label} matches the committed CSV")


def count_line(figure: dict) -> str:
    prefix = figure["segment_id"][:6]
    base = (
        f"{figure['kind']} {prefix} frame {figure['frame_index']}: "
        f"tracks {figure['n_tracks']} inliers {figure['n_inliers']}"
    )
    if figure["kind"] == "yaw":
        return (
            f"{base} (detected {figure['n_detected']}, "
            f"forward-backward dropped {figure['n_dropped']}, "
            f"outliers {figure['n_outliers']}, pose inliers {figure['n_pose_inliers']})"
        )
    return (
        f"{base} (detected {figure['n_detected']}, corners {figure['n_corners']}, "
        f"lane paint {figure['n_lane']}, dropped {figure['n_dropped']})"
    )


def single_name(figure: dict) -> str:
    return f"{figure['kind']}_{figure['segment_id'][:6]}_frame{figure['frame_index']}.png"


def iter_bgr_frames(video: Path, width: int, height: int):
    """Full-resolution color frames, same ffmpeg input flags as the gray tracker."""
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-probesize", "5000000", "-analyzeduration", "5000000",
        "-f", "hevc", "-i", str(video),
        "-pix_fmt", "bgr24", "-fps_mode", "passthrough",
        "-f", "rawvideo", "pipe:1",
    ]
    proc = subprocess_popen(cmd)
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
            print(f"  ffmpeg exited {code} while decoding {video.name} in color")


def subprocess_popen(cmd: list[str]):
    import subprocess

    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)


def resize_bgr(image: np.ndarray, width: int, height: int) -> np.ndarray:
    interp = cv2.INTER_AREA if width < image.shape[1] else cv2.INTER_CUBIC
    return cv2.resize(image, (width, height), interpolation=interp)


def shade_band(image: np.ndarray, top: int | None, color: tuple[int, int, int], bottom: int | None = None) -> None:
    if top is not None:
        region = image[:top]
    else:
        region = image[bottom:]
    if region.size == 0:
        return
    slab = np.empty_like(region)
    slab[:] = color
    blended = cv2.addWeighted(slab, 0.42, region, 0.58, 0)
    if top is not None:
        image[:top] = blended
    else:
        image[bottom:] = blended


def scale_contours(mask: np.ndarray, sx: float, sy: float) -> list[np.ndarray]:
    contours, _hierarchy = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    scaled = []
    for contour in contours:
        pts = contour.astype(np.float64)
        pts[:, 0, 0] *= sx
        pts[:, 0, 1] *= sy
        scaled.append(np.round(pts).astype(np.int32))
    return scaled


def draw_arrow(image: np.ndarray, start: np.ndarray, end: np.ndarray | None, color: tuple[int, int, int], thickness: int) -> None:
    height, width = image.shape[:2]
    a = (int(round(float(start[0]))), int(round(float(start[1]))))
    if end is None or not np.isfinite(end).all():
        cv2.circle(image, a, thickness + 1, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(image, a, max(1, thickness), color, -1, cv2.LINE_AA)
        return
    b = (int(round(float(end[0]))), int(round(float(end[1]))))
    if abs(a[0] - b[0]) + abs(a[1] - b[1]) < 2:
        cv2.circle(image, a, thickness + 1, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(image, a, max(1, thickness), color, -1, cv2.LINE_AA)
        return
    if max(abs(b[0]), abs(b[1])) > max(width, height) * 3:
        cv2.circle(image, a, thickness + 1, color, -1, cv2.LINE_AA)
        return
    cv2.arrowedLine(image, a, b, (0, 0, 0), thickness + 2, cv2.LINE_AA, tipLength=0.28)
    cv2.arrowedLine(image, a, b, color, thickness, cv2.LINE_AA, tipLength=0.28)


def draw_point_marker(image: np.ndarray, point: np.ndarray, kind: int, color: tuple[int, int, int], radius: int) -> None:
    center = (int(round(float(point[0]))), int(round(float(point[1]))))
    if kind == 0:
        cv2.circle(image, center, radius + 1, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(image, center, radius, color, -1, cv2.LINE_AA)
        return
    size = radius * 2 + 2
    cv2.drawMarker(image, center, (0, 0, 0), cv2.MARKER_DIAMOND, size + 3, 2, cv2.LINE_AA)
    cv2.drawMarker(image, center, color, cv2.MARKER_DIAMOND, size, 2, cv2.LINE_AA)


def draw_vanishing_point(image: np.ndarray, point: np.ndarray, radius: int) -> None:
    center = (int(round(float(point[0]))), int(round(float(point[1]))))
    height, width = image.shape[:2]
    if not (-radius <= center[0] <= width + radius and -radius <= center[1] <= height + radius):
        return
    cv2.circle(image, center, radius + 2, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(image, center, radius, SPEED_COLOR["vp"], 2, cv2.LINE_AA)
    cv2.drawMarker(image, center, SPEED_COLOR["vp"], cv2.MARKER_CROSS, radius * 2, 2, cv2.LINE_AA)
    cv2.putText(image, "VP", (center[0] + radius + 4, center[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(image, "VP", (center[0] + radius + 4, center[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.7, SPEED_COLOR["vp"], 1, cv2.LINE_AA)


def font(size: int, bold: bool) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_BOLD if bold else FONT, size)


def fit_font(text: str, max_width: int, size: int, bold: bool) -> ImageFont.FreeTypeFont:
    while size > 11:
        face = font(size, bold)
        if text_width(text, face) <= max_width:
            return face
        size -= 1
    return font(11, bold)


def text_width(text: str, face: ImageFont.FreeTypeFont) -> int:
    box = face.getbbox(text)
    return box[2] - box[0]


def bgr_to_rgb(color: tuple[int, int, int]) -> tuple[int, int, int]:
    return (color[2], color[1], color[0])


def write_png(image: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise SystemExit(f"could not write {path}")


if __name__ == "__main__":
    sys.exit(main())
