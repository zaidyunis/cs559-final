# cs559-final

Local inspection of a few [commaai/comma5k](https://huggingface.co/datasets/commaai/comma5k) segments. The script downloads 3–5 one-minute drives and plots dataset ground-truth speed and yaw rate. It does not train a model, and it does not run KLT or VGGT.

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
