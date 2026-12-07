#!/usr/bin/env python3
"""Compare classical and VGGT ego-motion from the committed per-frame CSVs.

This script does not rerun either estimator. It only reads:

- ``results/classical_yaw/<segment_id>_classical_yaw.csv``
- ``results/classical_speed/<segment_id>_classical_speed.csv``
- ``results/vggt/<segment_id>_vggt.csv``

Yaw files leave speed empty. Speed files leave yaw empty. VGGT files fill
both. Rows join on ``segment_id`` and ``frame_index``. Yaw in the CSVs is
rad/s; the table reports deg/s (multiply by 180/π). Speed is m/s. Positive
yaw is a right turn. Ground-truth yaw is blank below 1 m/s and is not filled
in from another file.

Scoring
-------
``paired_both_estimates``
    Frames where classical and VGGT both have an estimate and ground truth
    is present. Both methods, and the baseline on that row, use this set.
``classical_own_frames``
    Frames where classical has an estimate and ground truth is present.
``vggt_own_frames``
    Frames where VGGT has an estimate and ground truth is present.

Coverage is the percent of frames with an estimate. It does not depend on
ground truth. The overall row pools scored frames. It is not the mean of
the segment MAEs.

``not_turning`` predicts yaw rate 0. ``constant_speed_oracle`` predicts each
segment's mean ground-truth speed (every frame with a ground-truth speed).
The overall constant-speed row applies those per-segment means. It is not
one global mean.

The scale section is a diagnostic, not a headline result. ``loo_scale`` is
the median of per-frame VGGT/GT speed ratios on the other three segments,
pooled (one median, not the median of three medians). Frames with ground-truth
speed 0 are left out of the ratio. Corrected speed is VGGT speed divided by
that factor. The committed VGGT CSVs are not rewritten.

Run from the repository root, in the venv that has this repo's requirements:

    python scripts/compare.py
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np

from yaw_table import COLUMNS

SEGMENT_IDS = (
    "0015e2f94f91f4ea43daf124f05fe861",
    "001774ef60cf6c43657cd317035fae58",
    "001fe1e53f1d0bb6652b01e10fe33513",
    "002c388a95dba92f8a990e0cf5d259ea",
)

RAD_TO_DEG = 180.0 / math.pi

FRAME_SETS = (
    "paired_both_estimates",
    "classical_own_frames",
    "vggt_own_frames",
)

YAW_METHODS = {
    "paired_both_estimates": ("classical", "vggt", "not_turning"),
    "classical_own_frames": ("classical", "not_turning"),
    "vggt_own_frames": ("vggt", "not_turning"),
}

SPEED_METHODS = {
    "paired_both_estimates": ("classical", "vggt", "constant_speed_oracle"),
    "classical_own_frames": ("classical", "constant_speed_oracle"),
    "vggt_own_frames": ("vggt", "constant_speed_oracle"),
}

HEADLINE_COLUMNS = (
    "segment_id",
    "metric",
    "frame_set",
    "method",
    "mae",
    "unit",
    "n_scored",
    "n_frames",
    "coverage_pct",
)

DIAGNOSTIC_COLUMNS = (
    "segment_id",
    "median_vggt_gt_ratio",
    "n_ratio_frames",
    "loo_scale",
    "n_train_frames",
    "corrected_speed_mae_vggt_own_m_s",
    "uncorrected_speed_mae_vggt_own_m_s",
    "n_vggt_own",
    "corrected_speed_mae_paired_m_s",
    "uncorrected_speed_mae_paired_m_s",
    "n_paired",
    "scale_fit",
)

SEGMENT_SCALE_FIT = (
    "median of per-frame VGGT/GT ratios on the other 3 segments, pooled; "
    "corrected speed = VGGT speed / loo_scale"
)
OVERALL_SCALE_FIT = (
    "median_vggt_gt_ratio pools all 4 segments and is not applied; "
    "corrected MAE pools each held-out segment after VGGT speed / that segment's loo_scale"
)

HEADLINE_PREAMBLE = """\
# Classical vs VGGT

Built by `scripts/compare.py` from the committed per-frame CSVs in `results/classical_yaw/`, `results/classical_speed/`, and `results/vggt/`. Those files are only read. Yaw in the CSVs is rad/s; yaw MAE here is deg/s (multiplied by 180/π). Speed is m/s. Positive yaw is a right turn. Ground-truth yaw is blank below 1 m/s and is not filled in.

Overlay plots, one per segment, are `results/comparison/<segment_id>_overlay.png`. Yaw on the plot is deg/s. VGGT yaw is drawn with markers because a value is present about every 5th frame.

## Headline

Two scoring rules. The `frame_set` column names which one a row uses. Baselines on a row use that same set of frames.

| frame_set | frames that are scored |
| --- | --- |
| `paired_both_estimates` | Classical and VGGT both have an estimate, and ground truth is present. |
| `classical_own_frames` | Classical has an estimate, and ground truth is present. |
| `vggt_own_frames` | VGGT has an estimate, and ground truth is present. |

`coverage_pct` is the percent of frames with an estimate. It ignores ground truth, so it is the same on every frame set for a method. `n_scored` is the number of frames in the MAE. `n_frames` is the segment length (the union of `frame_index` across the three CSVs).

`not_turning` predicts yaw rate 0. `constant_speed_oracle` predicts that segment's mean ground-truth speed, the mean of every frame with a ground-truth speed. The `overall` constant-speed rows apply those per-segment means. They are not one global mean. `overall` MAE pools every scored frame. It is not the mean of the four segment MAEs. Overall coverage pools frames the same way.

"""

DIAGNOSTIC_PREAMBLE = """\
## Scale diagnostic

Not a headline result. The committed VGGT CSVs are not rewritten with scaled speeds.

`median_vggt_gt_ratio` is the median of per-frame VGGT speed / ground-truth speed where both are present and ground-truth speed is not 0.

`loo_scale` is one scale factor fit on the other three segments: the median of their per-frame VGGT/GT ratios pooled together, not the median of the three segment medians. Corrected speed on the held-out segment is VGGT speed divided by `loo_scale`. The `overall` corrected MAE pools those four held-out segments. The `overall` median ratio pools all four segments and is not the factor that was applied.

"""


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def as_float(text: str | None) -> float:
    if text is None:
        return np.nan
    stripped = text.strip()
    if stripped == "":
        return np.nan
    value = float(stripped)
    if not math.isfinite(value):
        return np.nan
    return value


def load_by_frame(path: Path, segment_id: str) -> dict[int, dict[str, str]]:
    if not path.is_file():
        raise SystemExit(f"missing committed CSV: {path}")
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        missing = [column for column in COLUMNS if column not in fieldnames]
        if missing:
            raise SystemExit(f"{path} is missing columns {missing}")
        rows: dict[int, dict[str, str]] = {}
        for row in reader:
            if row.get("segment_id") != segment_id:
                raise SystemExit(
                    f"{path} has segment_id {row.get('segment_id')!r}, expected {segment_id}"
                )
            frame_index = int(row["frame_index"])
            if frame_index in rows:
                raise SystemExit(f"{path} repeats frame_index {frame_index}")
            rows[frame_index] = row
    if not rows:
        raise SystemExit(f"{path} has no data rows")
    return rows


def column_array(rows: dict[int, dict[str, str]], frames: list[int], column: str) -> np.ndarray:
    return np.array([as_float(rows[frame][column]) if frame in rows else np.nan for frame in frames], dtype=float)


def warn_ground_truth(
    label: str,
    segment_id: str,
    primary: np.ndarray,
    other: np.ndarray,
    atol: float,
    warnings: list[str],
) -> None:
    both = np.isfinite(primary) & np.isfinite(other)
    if both.any():
        delta = float(np.max(np.abs(primary[both] - other[both])))
        if delta > atol:
            warnings.append(
                f"{segment_id} {label} ground truth differs from the VGGT CSV by up to {delta:.6g}; "
                "the classical file is used"
            )
    invented = int((~np.isfinite(primary) & np.isfinite(other)).sum())
    if invented:
        warnings.append(
            f"{segment_id} {label} ground truth is blank in the classical CSV and filled in the VGGT CSV "
            f"on {invented} frames; those blanks are kept"
        )


class Segment:
    def __init__(
        self,
        segment_id: str,
        frame_index: np.ndarray,
        timestamp_s: np.ndarray,
        yaw_gt: np.ndarray,
        speed_gt: np.ndarray,
        classical_yaw: np.ndarray,
        classical_speed: np.ndarray,
        vggt_yaw: np.ndarray,
        vggt_speed: np.ndarray,
    ) -> None:
        self.segment_id = segment_id
        self.frame_index = frame_index
        self.timestamp_s = timestamp_s
        self.yaw_gt = yaw_gt
        self.speed_gt = speed_gt
        self.classical_yaw = classical_yaw
        self.classical_speed = classical_speed
        self.vggt_yaw = vggt_yaw
        self.vggt_speed = vggt_speed

    @property
    def n_frames(self) -> int:
        return int(self.frame_index.size)

    def time_from_start(self) -> np.ndarray:
        finite = self.timestamp_s[np.isfinite(self.timestamp_s)]
        origin = float(finite[0]) if finite.size else 0.0
        return self.timestamp_s - origin

    def speed_oracle(self) -> float:
        mask = np.isfinite(self.speed_gt)
        if not mask.any():
            return float("nan")
        return float(np.mean(self.speed_gt[mask]))


def load_segment(results: Path, segment_id: str, warnings: list[str]) -> Segment:
    yaw_rows = load_by_frame(results / "classical_yaw" / f"{segment_id}_classical_yaw.csv", segment_id)
    speed_rows = load_by_frame(results / "classical_speed" / f"{segment_id}_classical_speed.csv", segment_id)
    vggt_rows = load_by_frame(results / "vggt" / f"{segment_id}_vggt.csv", segment_id)
    frames = sorted(set(yaw_rows) | set(speed_rows) | set(vggt_rows))
    if set(yaw_rows) != set(speed_rows) or set(yaw_rows) != set(vggt_rows):
        warnings.append(
            f"{segment_id} frame_index sets differ "
            f"(yaw {len(yaw_rows)}, speed {len(speed_rows)}, vggt {len(vggt_rows)}); joining the union"
        )
    timestamp = column_array(yaw_rows, frames, "timestamp_s")
    speed_timestamp = column_array(speed_rows, frames, "timestamp_s")
    vggt_timestamp = column_array(vggt_rows, frames, "timestamp_s")
    for label, other in (("classical speed", speed_timestamp), ("VGGT", vggt_timestamp)):
        both = np.isfinite(timestamp) & np.isfinite(other)
        if both.any() and float(np.max(np.abs(timestamp[both] - other[both]))) > 1e-6:
            warnings.append(f"{segment_id} timestamp_s differs between classical yaw and {label}; classical yaw is used")
    yaw_gt = column_array(yaw_rows, frames, "yaw_rate_gt")
    speed_gt = column_array(speed_rows, frames, "speed_gt")
    warn_ground_truth("yaw", segment_id, yaw_gt, column_array(vggt_rows, frames, "yaw_rate_gt"), 1e-6, warnings)
    warn_ground_truth("speed", segment_id, speed_gt, column_array(vggt_rows, frames, "speed_gt"), 1e-4, warnings)
    return Segment(
        segment_id=segment_id,
        frame_index=np.array(frames, dtype=int),
        timestamp_s=timestamp,
        yaw_gt=yaw_gt,
        speed_gt=speed_gt,
        classical_yaw=column_array(yaw_rows, frames, "yaw_rate_est"),
        classical_speed=column_array(speed_rows, frames, "speed_est"),
        vggt_yaw=column_array(vggt_rows, frames, "yaw_rate_est"),
        vggt_speed=column_array(vggt_rows, frames, "speed_est"),
    )


def yaw_prediction(segment: Segment, method: str) -> np.ndarray:
    if method == "classical":
        return segment.classical_yaw * RAD_TO_DEG
    if method == "vggt":
        return segment.vggt_yaw * RAD_TO_DEG
    if method == "not_turning":
        return np.zeros(segment.n_frames, dtype=float)
    raise KeyError(method)


def speed_prediction(segment: Segment, method: str) -> np.ndarray:
    if method == "classical":
        return segment.classical_speed
    if method == "vggt":
        return segment.vggt_speed
    if method == "constant_speed_oracle":
        return np.full(segment.n_frames, segment.speed_oracle(), dtype=float)
    raise KeyError(method)


def yaw_masks(segment: Segment) -> dict[str, np.ndarray]:
    classical = np.isfinite(segment.classical_yaw)
    vggt = np.isfinite(segment.vggt_yaw)
    truth = np.isfinite(segment.yaw_gt)
    return {
        "paired_both_estimates": classical & vggt & truth,
        "classical_own_frames": classical & truth,
        "vggt_own_frames": vggt & truth,
    }


def speed_masks(segment: Segment) -> dict[str, np.ndarray]:
    classical = np.isfinite(segment.classical_speed)
    vggt = np.isfinite(segment.vggt_speed)
    truth = np.isfinite(segment.speed_gt)
    return {
        "paired_both_estimates": classical & vggt & truth,
        "classical_own_frames": classical & truth,
        "vggt_own_frames": vggt & truth,
    }


def estimate_count(segment: Segment, metric: str, method: str) -> int | None:
    if method not in ("classical", "vggt"):
        return None
    if metric == "yaw_rate":
        series = segment.classical_yaw if method == "classical" else segment.vggt_yaw
    elif metric == "speed":
        series = segment.classical_speed if method == "classical" else segment.vggt_speed
    else:
        raise KeyError(metric)
    return int(np.isfinite(series).sum())


def absolute_errors(prediction: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    scored = mask & np.isfinite(prediction) & np.isfinite(truth)
    return np.abs(prediction[scored] - truth[scored])


def mean_absolute(errors: list[np.ndarray]) -> tuple[float, int]:
    if not errors:
        return float("nan"), 0
    pooled = np.concatenate(errors)
    if pooled.size == 0:
        return float("nan"), 0
    return float(np.mean(pooled)), int(pooled.size)


def fmt_mae(value: float) -> str:
    if not math.isfinite(value):
        return ""
    return f"{value:.4f}"


def fmt_ratio(value: float) -> str:
    if not math.isfinite(value):
        return ""
    return f"{value:.6f}"


def fmt_coverage(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{value:.2f}"


def coverage_pct(n_estimates: int | None, n_frames: int) -> float | None:
    if n_estimates is None or n_frames == 0:
        return None
    return 100.0 * n_estimates / n_frames


def headline_rows(segments: list[Segment]) -> tuple[list[dict[str, str]], dict[tuple[str, str, str, str], tuple[float, int]]]:
    """Return formatted rows and raw (mae, n) keyed by segment, metric, frame set, method."""
    raw: dict[tuple[str, str, str, str], tuple[float, int]] = {}
    rows: list[dict[str, str]] = []
    groups: list[tuple[str, list[Segment]]] = [(segment.segment_id, [segment]) for segment in segments]
    groups.append(("overall", segments))
    for segment_id, group in groups:
        n_frames = sum(segment.n_frames for segment in group)
        for metric, methods, masks_for, predict, truth_of, unit in (
            ("yaw_rate", YAW_METHODS, yaw_masks, yaw_prediction, lambda segment: segment.yaw_gt * RAD_TO_DEG, "deg/s"),
            ("speed", SPEED_METHODS, speed_masks, speed_prediction, lambda segment: segment.speed_gt, "m/s"),
        ):
            for frame_set in FRAME_SETS:
                for method in methods[frame_set]:
                    errors = [
                        absolute_errors(
                            predict(segment, method),
                            truth_of(segment),
                            masks_for(segment)[frame_set],
                        )
                        for segment in group
                    ]
                    mae, n_scored = mean_absolute(errors)
                    raw[(segment_id, metric, frame_set, method)] = (mae, n_scored)
                    n_estimates = None
                    if method in ("classical", "vggt"):
                        n_estimates = sum(estimate_count(segment, metric, method) or 0 for segment in group)
                    rows.append({
                        "segment_id": segment_id,
                        "metric": metric,
                        "frame_set": frame_set,
                        "method": method,
                        "mae": fmt_mae(mae),
                        "unit": unit,
                        "n_scored": str(n_scored),
                        "n_frames": str(n_frames),
                        "coverage_pct": fmt_coverage(coverage_pct(n_estimates, n_frames)),
                    })
    return rows, raw


def speed_ratios(segment: Segment) -> np.ndarray:
    """Per-frame VGGT/GT speed. Ground-truth speed of 0 is skipped."""
    mask = np.isfinite(segment.vggt_speed) & np.isfinite(segment.speed_gt) & (segment.speed_gt != 0.0)
    return segment.vggt_speed[mask] / segment.speed_gt[mask]


def corrected_errors(segment: Segment, scale: float, mask: np.ndarray) -> np.ndarray:
    if not math.isfinite(scale) or scale == 0.0:
        return np.array([], dtype=float)
    prediction = segment.vggt_speed / scale
    return absolute_errors(prediction, segment.speed_gt, mask)


def diagnostic_rows(segments: list[Segment]) -> list[dict[str, str]]:
    ratios = {segment.segment_id: speed_ratios(segment) for segment in segments}
    rows: list[dict[str, str]] = []
    pooled_ratio = np.concatenate([ratios[segment.segment_id] for segment in segments]) if segments else np.array([])
    own_errors: list[np.ndarray] = []
    paired_errors: list[np.ndarray] = []
    own_raw: list[np.ndarray] = []
    paired_raw: list[np.ndarray] = []
    for segment in segments:
        train = [ratios[other.segment_id] for other in segments if other.segment_id != segment.segment_id]
        train_ratios = np.concatenate(train) if train else np.array([])
        scale = float(np.median(train_ratios)) if train_ratios.size else float("nan")
        own_mask = speed_masks(segment)["vggt_own_frames"]
        paired_mask = speed_masks(segment)["paired_both_estimates"]
        own = corrected_errors(segment, scale, own_mask)
        paired = corrected_errors(segment, scale, paired_mask)
        raw_own = absolute_errors(segment.vggt_speed, segment.speed_gt, own_mask)
        raw_paired = absolute_errors(segment.vggt_speed, segment.speed_gt, paired_mask)
        own_errors.append(own)
        paired_errors.append(paired)
        own_raw.append(raw_own)
        paired_raw.append(raw_paired)
        segment_ratio = ratios[segment.segment_id]
        rows.append({
            "segment_id": segment.segment_id,
            "median_vggt_gt_ratio": fmt_ratio(float(np.median(segment_ratio)) if segment_ratio.size else float("nan")),
            "n_ratio_frames": str(int(segment_ratio.size)),
            "loo_scale": fmt_ratio(scale),
            "n_train_frames": str(int(train_ratios.size)),
            "corrected_speed_mae_vggt_own_m_s": fmt_mae(float(np.mean(own)) if own.size else float("nan")),
            "uncorrected_speed_mae_vggt_own_m_s": fmt_mae(float(np.mean(raw_own)) if raw_own.size else float("nan")),
            "n_vggt_own": str(int(raw_own.size)),
            "corrected_speed_mae_paired_m_s": fmt_mae(float(np.mean(paired)) if paired.size else float("nan")),
            "uncorrected_speed_mae_paired_m_s": fmt_mae(float(np.mean(raw_paired)) if raw_paired.size else float("nan")),
            "n_paired": str(int(raw_paired.size)),
            "scale_fit": SEGMENT_SCALE_FIT,
        })
    own_mae, _ = mean_absolute(own_errors)
    paired_mae, _ = mean_absolute(paired_errors)
    raw_own_mae, n_own = mean_absolute(own_raw)
    raw_paired_mae, n_paired = mean_absolute(paired_raw)
    rows.append({
        "segment_id": "overall",
        "median_vggt_gt_ratio": fmt_ratio(float(np.median(pooled_ratio)) if pooled_ratio.size else float("nan")),
        "n_ratio_frames": str(int(pooled_ratio.size)),
        "loo_scale": "",
        "n_train_frames": "",
        "corrected_speed_mae_vggt_own_m_s": fmt_mae(own_mae),
        "uncorrected_speed_mae_vggt_own_m_s": fmt_mae(raw_own_mae),
        "n_vggt_own": str(n_own),
        "corrected_speed_mae_paired_m_s": fmt_mae(paired_mae),
        "uncorrected_speed_mae_paired_m_s": fmt_mae(raw_paired_mae),
        "n_paired": str(n_paired),
        "scale_fit": OVERALL_SCALE_FIT,
    })
    return rows


def check_diagnostic_matches_headline(headline_raw: dict, diagnostic: list[dict[str, str]]) -> None:
    """Uncorrected diagnostic MAE must be the headline VGGT speed MAE."""
    for row in diagnostic:
        segment_id = row["segment_id"]
        for frame_set, column, n_column in (
            ("vggt_own_frames", "uncorrected_speed_mae_vggt_own_m_s", "n_vggt_own"),
            ("paired_both_estimates", "uncorrected_speed_mae_paired_m_s", "n_paired"),
        ):
            mae, n_scored = headline_raw[(segment_id, "speed", frame_set, "vggt")]
            if fmt_mae(mae) != row[column] or str(n_scored) != row[n_column]:
                raise SystemExit(
                    f"diagnostic uncorrected speed MAE does not match the headline for {segment_id} {frame_set}"
                )


def markdown_table(rows: list[dict[str, str]], columns: tuple[str, ...]) -> str:
    header = "| " + " | ".join(columns) + " |"
    rule = "| " + " | ".join("---" for _ in columns) + " |"
    body = ["| " + " | ".join(row[column] for column in columns) + " |" for row in rows]
    return "\n".join([header, rule, *body])


def write_csv(path: Path, rows: list[dict[str, str]], columns: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def comparison_markdown(headline: list[dict[str, str]], diagnostic: list[dict[str, str]]) -> str:
    return (
        HEADLINE_PREAMBLE
        + markdown_table(headline, HEADLINE_COLUMNS)
        + "\n\n"
        + DIAGNOSTIC_PREAMBLE
        + markdown_table(diagnostic, DIAGNOSTIC_COLUMNS)
        + "\n"
    )


def plot_overlay(segment: Segment, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    time_s = segment.time_from_start()
    figure, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, constrained_layout=True)
    speed = axes[0]
    speed.plot(time_s, segment.speed_gt, color="#b85c38", linewidth=1.2, label="ground truth")
    speed.plot(time_s, segment.classical_speed, color="#1f4e79", linewidth=1.0, label="classical")
    speed.plot(time_s, segment.vggt_speed, color="#2a9d8f", linewidth=1.0, label="VGGT")
    speed.set_ylabel("speed (m/s)")
    speed.set_title("speed")
    speed.grid(True, alpha=0.3)
    speed.legend(loc="best")

    yaw = axes[1]
    yaw.axhline(0.0, color="0.75", linewidth=0.6, zorder=0)
    yaw.plot(time_s, segment.yaw_gt * RAD_TO_DEG, color="#b85c38", linewidth=1.2, label="ground truth", zorder=1)
    yaw.plot(time_s, segment.classical_yaw * RAD_TO_DEG, color="#1f4e79", linewidth=1.0, label="classical", zorder=2)
    yaw.plot(
        time_s,
        segment.vggt_yaw * RAD_TO_DEG,
        linestyle="none",
        marker="o",
        markersize=4,
        markerfacecolor="#2a9d8f",
        markeredgecolor="#1d6b61",
        markeredgewidth=0.4,
        label="VGGT",
        zorder=3,
    )
    yaw.set_ylabel("yaw rate (deg/s)")
    yaw.set_xlabel("time from segment start (s)\npositive yaw is a right turn; ground truth is blank below 1 m/s")
    yaw.set_title("yaw rate")
    yaw.grid(True, alpha=0.3)
    yaw.legend(loc="best")
    figure.suptitle(f"{segment.segment_id}  classical vs VGGT", fontsize=11)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.close(figure)


def main() -> int:
    results = repo_root() / "results"
    out_dir = results / "comparison"
    warnings: list[str] = []
    segments = [load_segment(results, segment_id, warnings) for segment_id in SEGMENT_IDS]
    headline, headline_raw = headline_rows(segments)
    diagnostic = diagnostic_rows(segments)
    check_diagnostic_matches_headline(headline_raw, diagnostic)

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "comparison.csv"
    diagnostic_path = out_dir / "scale_diagnostic.csv"
    markdown_path = out_dir / "comparison.md"
    write_csv(csv_path, headline, HEADLINE_COLUMNS)
    write_csv(diagnostic_path, diagnostic, DIAGNOSTIC_COLUMNS)
    markdown = comparison_markdown(headline, diagnostic)
    markdown_path.write_text(markdown)

    plot_paths = []
    for segment in segments:
        plot_path = out_dir / f"{segment.segment_id}_overlay.png"
        plot_overlay(segment, plot_path)
        plot_paths.append(plot_path)

    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)
    sys.stdout.write(markdown)
    print()
    print(f"wrote {markdown_path}")
    print(f"wrote {csv_path}")
    print(f"wrote {diagnostic_path}")
    for plot_path in plot_paths:
        print(f"wrote {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
