# cs559-final

Local inspection of a few [commaai/comma5k](https://huggingface.co/datasets/commaai/comma5k) segments. One script plots dataset ground-truth speed and yaw rate. Another estimates scale-free yaw rate from the narrow road camera with KLT, RANSAC, and an essential matrix. A third recovers metric speed from the ground plane and a known camera height. A Colab notebook runs VGGT zero-shot on the same segments. Nothing here trains or fine-tunes a model.

## Setup

Python 3.10+ and ffmpeg (to read HEVC resolution).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If `ffprobe` is not already on `PATH`:

```bash
# Ubuntu/Debian
sudo apt-get install -y ffmpeg
# macOS
brew install ffmpeg
```

PyAV is an optional decoder when ffmpeg is not installed: `pip install av`. Without either one, the script says so and still inspects `localizer.safetensors` and the rlog.

## Run

From the repository root:

```bash
python scripts/inspect_comma5k.py
```

That downloads 4 pinned segments (about 150 MB each: narrow `fcamera.hevc`, wide `ecamera.hevc`, `rlog.zst`, `localizer.safetensors`, and the small `frame_info.safetensors`). Use `--count 3` or `--count 5` to stay in the 3–5 segment limit. Nothing here snapshots the full dataset.

Downloaded files go to `data/comma5k/`. Plots go to `output/plots/<segment_id>_speed_yaw.png`. Both directories are gitignored.

Each plot has two traces from `localizer.safetensors`:

- Speed is the magnitude of the ECEF velocity in `states[:, 7:10]`.
- Yaw rate is the time derivative of course, `atan2(v_east, v_north)`, after rotating that velocity into the local east-north-up frame with the ECEF position in `states[:, :3]`. Samples slower than 1 m/s are left off the yaw trace because course is not defined when the car is stopped.

The script also prints camera resolution, every localizer tensor key and shape, rlog message counts, and per-segment mean/median speed, mean yaw rate, and mean absolute yaw rate. Signed mean yaw rate can sit near zero when left and right turns cancel.

Ground-truth yaw is written to `output/tables/<segment_id>_localizer_gt.csv` with the shared columns in `scripts/yaw_table.py`. The estimate column is empty.

## Classical yaw rate

`scripts/classical_yaw.py` tracks corners on `fcamera.hevc`, fits an essential matrix with RANSAC, and reads yaw rate from the rotation. It does not recover metric speed. Run it from the repository root after the same setup:

```bash
python scripts/classical_yaw.py
```

It uses the same pinned segments. The segment files do not contain a camera matrix. For the 1928×1208 narrow camera the script assumes the openpilot pinhole model: focal length 2648 px and principal point at the image center. The assumption is stated in the script docstring.

Per-frame rows go to `output/tables/<segment_id>_classical_yaw.csv`. The shared columns, from `scripts/yaw_table.py`, are `segment_id`, `frame_index`, `timestamp_s`, `yaw_rate_est`, `yaw_rate_gt`, `speed_est`, `speed_gt`. This script leaves the two speed columns empty. It prints the mean absolute yaw-rate error for each segment and writes `output/plots/<segment_id>_classical_yaw.png`. A short numeric summary is `results/classical_yaw_summary.json`.

## Metric speed

`scripts/classical_speed.py` recovers speed in m/s from the ground plane. Yaw rate does not need a scale; speed does. The segment files do not contain a measured camera height, so the script uses the openpilot prior for a comma three / 3X road camera: **1.22 m** (`HEIGHT_INIT` in `openpilot/selfdrive/locationd/calibrationd.py`). The assumption is stated in the script docstring. Speed scales linearly with that height.

Road corners are tracked between consecutive frames and back-projected onto the ground plane. The essential-matrix yaw removes the small rotational part of that motion; the speed is the flow-weighted median of the tracks that move away from the vanishing point. A four-frame baseline, which is what the yaw script uses, shifts the nearby road too far for the tracker and underestimates speed. Run it from the repository root after the same setup:

```bash
python scripts/classical_speed.py
```

Same pinned segments. Per-frame rows go to `output/tables/<segment_id>_classical_speed.csv` with `speed_est` and `speed_gt` filled. The script prints the mean absolute speed error for each segment, in m/s, and writes `output/plots/<segment_id>_classical_speed.png` plus `results/plots/` and `results/classical_speed_summary.json`. Video stays in `data/comma5k/` and is gitignored.

## VGGT zero-shot

`notebooks/vggt_comma5k.ipynb` runs the published VGGT-1B checkpoint on short windows of the narrow `fcamera.hevc`. There is no training and no fine-tuning. Run it in Google Colab with a GPU. The notebook's first section is the install and the run steps. This repo does not download the VGGT weights.

Yaw rate is the relative rotation about the calibrated down axis, the same sign as `classical_yaw.py` (positive is a right turn). It does not need a metric scale. VGGT's translation and depth are up to one scale per window. Speed uses the same scale recovery as `classical_speed.py`: a ground plane and a camera height of **1.22 m**, the openpilot `HEIGHT_INIT` prior for a comma three / 3X road camera. comma5k does not store a measured height. Speed scales linearly with that assumption. The note is in the notebook and in `scripts/vggt_ego.py`.

From the repository root, after the notebook's install, on a CUDA machine:

```bash
python scripts/vggt_ego.py
```

`python scripts/vggt_ego.py --check` tests the yaw sign and the ground-plane scale on a synthetic road. It does not load VGGT.

Per-frame rows go to `output/tables/<segment_id>_vggt.csv`. The columns are the shared ones in `scripts/yaw_table.py`: `segment_id`, `frame_index`, `timestamp_s`, `yaw_rate_est`, `yaw_rate_gt`, `speed_est`, `speed_gt`. Both estimate columns are filled. Classical yaw and classical speed stay in their own files, so the file name is how the methods are told apart. The script prints mean absolute yaw error in deg/s and mean absolute speed error in m/s, beside the classical numbers already in `results/`. Those classical spans are about 0.30 to 4.22 deg/s and 1.17 to 3.98 m/s. The VGGT numbers are whatever the Colab run prints. That run is committed as `results/vggt_summary.json`, `results/plots/<segment_id>_vggt.png`, and `results/vggt/<segment_id>_vggt.csv`. The classical per-frame tables for those segments are committed as `results/classical_yaw/<segment_id>_classical_yaw.csv` and `results/classical_speed/<segment_id>_classical_speed.csv`.

## Comparison

`scripts/compare.py` builds the classical vs VGGT table from those committed per-frame CSVs. It does not rerun either method and does not rewrite the CSVs.

From the repository root, in the venv from the setup above (`numpy` and `matplotlib` are already in `requirements.txt`):

```bash
python scripts/compare.py
```

It reads `results/classical_yaw/`, `results/classical_speed/`, and `results/vggt/`, prints the tables, and writes:

- `results/comparison/comparison.md` and `results/comparison/comparison.csv` — per segment and overall: yaw MAE in deg/s, speed MAE in m/s, and coverage (percent of frames with an estimate). One set of rows scores frames where both methods have an estimate. Another scores each method on all of its own frames. `not_turning` (yaw = 0) and `constant_speed_oracle` (each segment's mean ground-truth speed) use those same frames.
- `results/comparison/scale_diagnostic.csv`, also under its own heading in the markdown. The leave-one-out speed scale is a diagnostic, not a headline result. The factor is the median of the per-frame VGGT/GT speed ratios on the other three segments, pooled. Corrected speed is VGGT speed divided by that factor. The VGGT CSVs stay as committed.
- `results/comparison/<segment_id>_overlay.png` — ground truth, classical, and VGGT on shared yaw and speed axes. VGGT yaw is markers, because it is filled about every fifth frame.

`python scripts/compare.py` also writes a camera-height check from those same CSVs. It rescales each method's committed `speed_est` by `h / 1.22` for heights 1.0, 1.1, 1.22, 1.3, 1.4, 1.6, 1.8, 2.0, and 2.1 m, and reports speed MAE on that method's own frames in `results/comparison/height_sensitivity.csv`, `results/comparison/comparison.md`, and `results/comparison/height_sensitivity.png`. Rescaling is exact for VGGT and approximate for classical, because the classical road band is defined in meters.

## Frame figures

`scripts/visualize_frames.py` draws the tracks behind a few classical frames for the report and the slides. It does not recompute the published estimates. The caption reads ground truth, the classical estimate, and the VGGT estimate from the committed CSVs in `results/classical_yaw/`, `results/classical_speed/`, and `results/vggt/`. Yaw in those files is rad/s and is shown in deg/s. Speed is m/s. A frame with no VGGT value leaves that part of the caption blank.

Yaw arrows are the same KLT tracks `classical_yaw.py` feeds to RANSAC: green inliers, red outliers, gray tracks dropped by the forward-backward check. The sky and hood mask is shaded. The CSV frame is the center of the four-frame window, so frame 901 is drawn from frame 899 to frame 903. Speed arrows are the road tracks `classical_speed.py` keeps or rejects, on the 6–20 m band, with the vanishing point marked. Corners and lane paint use different markers. That flow is one frame long.

From the repository root, with ffmpeg and the venv from the setup above:

```bash
python scripts/visualize_frames.py
```

The narrow-camera video is downloaded the same way as the classical scripts, into `data/comma5k/`, and is not committed. The script prints the track and inlier counts. PNGs are written to `results/figures/`: one image per frame, plus `yaw_success_vs_failure.png` and `speed_success_vs_failure.png`. The yaw composite is the success frame next to frame 607, where the forward-backward check drops most of the tracks. Frame 176, the larger numeric miss, is saved on its own.
