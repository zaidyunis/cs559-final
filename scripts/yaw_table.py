"""One motion table for the comma5k scripts.

``inspect_comma5k.py``, ``classical_yaw.py``, ``classical_speed.py``, and
``vggt_ego.py`` all write this file shape. The VGGT file is
``<segment_id>_vggt.csv`` and fills both estimate columns. The yaw script
leaves speed empty, and the speed script leaves yaw empty. The file name
is the method, so these seven columns stay the whole format. A column is
left empty when that script does not have the value.

Columns
-------
segment_id
    Hex id of the comma5k segment.
frame_index
    Zero-based index into ``fcamera.hevc`` when the row is a camera frame.
    Empty when the row is a localizer sample rather than a video frame
    (that is what the inspect script writes).
timestamp_s
    Seconds on the localizer clock. For a camera frame this is
    ``frame_info.safetensors`` ``fcamera/t``. For a localizer sample it is
    ``localizer.safetensors`` ``t``. Same clock either way.
yaw_rate_est
    Estimated yaw rate in radians per second. Empty when this row has no
    estimate. Positive is a right turn, the same sign as
    ``inspect_comma5k.ground_truth_series``.
yaw_rate_gt
    Ground-truth yaw rate in radians per second, the localizer course
    derivative. Empty when the car is slower than 1 m/s horizontally,
    where that derivative is not used.
speed_est
    Estimated speed in meters per second. Empty when this row has no
    speed estimate. This is a magnitude, the same quantity as ``speed_gt``.
speed_gt
    Ground-truth speed in meters per second, the magnitude of the ECEF
    velocity ``states[:, 7:10]``. Empty when this writer did not fill it.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

COLUMNS = (
    "segment_id",
    "frame_index",
    "timestamp_s",
    "yaw_rate_est",
    "yaw_rate_gt",
    "speed_est",
    "speed_gt",
)

_DECIMALS = {
    "timestamp_s": 9,
    "yaw_rate_est": 8,
    "yaw_rate_gt": 8,
    "speed_est": 4,
    "speed_gt": 4,
}


def write_yaw_csv(path: Path, rows: list[dict]) -> Path:
    """Write ``rows`` with ``COLUMNS`` in a stable order. Missing values are empty."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: format_cell(column, row.get(column)) for column in COLUMNS})
    return path


def format_cell(column: str, value) -> str:
    if value is None or value == "":
        return ""
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            value = value.item()
        except Exception:
            return ""
    if isinstance(value, bool):
        return ""
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.{_DECIMALS.get(column, 8)}f}"
    if isinstance(value, str):
        return value
    return str(value)
