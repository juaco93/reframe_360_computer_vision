# Reframe 360 Computer Vision

Offline computer-vision tools for reframing 360-degree soccer footage into a conventional 16:9 broadcast-style camera view.

The main renderer tracks the ball in an equirectangular 360 video, clamps all camera decisions to a user-selected match rectangle, optionally falls back to player-motion clusters when the ball is lost, and can run a two-pass future-aware camera planner for smoother pans.

## What Is Included

- `ball_tracker_360_fast.py` - main renderer and two-pass planner.
- `prelabel_ball_dataset.py` - auto-label extracted frames for YOLO fine-tuning.
- `review_ball_labels.py` - small local label-review UI for fixing ball boxes.
- `ball_tracker_360_legacy.py` - older reference script.
- `examples/match_setup.example.json` - example match-rectangle config.

Large files are intentionally not committed: source videos, rendered outputs, datasets, training runs, and model weights.

## Requirements

- Python 3.11 recommended.
- FFmpeg available in `PATH`.
- NVIDIA GPU strongly recommended for YOLO inference and NVENC output.
- PyTorch with CUDA if you want GPU inference/training.

Install Python dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For CUDA PyTorch, install the matching build from the official PyTorch instructions before or after the requirements install.

## Get A Ball Detector

You can use a generic YOLO model, but a soccer-ball-specific model works much better for tiny balls in 8K footage.

Example:

```powershell
Invoke-WebRequest `
  -Uri "https://huggingface.co/martinjolif/yolo-football-ball-detection/resolve/main/yolo-football-ball-detection.pt" `
  -OutFile ".\soccer_ball.pt"
```

That model uses class id `0` for `ball`.

## One-Time Setup

Run setup to draw the 16:9 match rectangle. The camera and detections are constrained to this area.

```powershell
.\.venv\Scripts\python.exe .\ball_tracker_360_fast.py .\0508.mp4 `
  --setup `
  --config .\match_setup.json
```

The setup wizard also lets you draw a tight ball sample. That sample can be used as a visual tie-breaker when multiple candidate balls are detected.

## Quick 15-Second Render

```powershell
.\.venv\Scripts\python.exe .\ball_tracker_360_fast.py .\0508.mp4 `
  --config .\match_setup.json `
  --duration 15 `
  --output .\test_reframed_15s.mp4 `
  --weights .\soccer_ball.pt `
  --ball-class 0 `
  --imgsz 1280 `
  --detect-every 2 `
  --detect-width 0
```

The defaults now use the GPU pipeline (`--async-read`, `--analyze-scale 0.5`, `--render-direct-ffmpeg`). On an RTX 3080 Ti the analysis pass runs at ~50 fps (NVDEC + half-resolution decode) and the planned render at ~90+ fps on 8K HEVC 10-bit footage, so a 53-minute 8K source two-pass renders in roughly 80 minutes instead of multiple hours.

## Two-Pass Future-Aware Render (Recommended Fast Path)

1. Analyze the whole video at half resolution and write detections/motion to CSV.
2. Plan a smooth camera path with future lookahead.
3. Render from the planned path with a single NVDEC -> sendcmd-crop -> NVENC FFmpeg pipeline (no Python in the render loop).

Single command:

```powershell
.\.venv\Scripts\python.exe .\ball_tracker_360_fast.py .\0508.mp4 `
  --config .\match_setup.json `
  --output .\match_twopass_4k.mp4 `
  --weights .\soccer_ball.pt `
  --ball-class 0 `
  --imgsz 1280 `
  --detect-every 2 `
  --detect-width 0 `
  --two-pass
```

Performance flags (all on by default):

- `--analyze-scale 0.5` decodes the analysis pass at half source resolution via NVDEC + `scale_cuda`. YOLO already downsamples to `--imgsz`, so detection quality is preserved. Use `1.0` to disable.
- `--render-direct-ffmpeg` runs the render pass entirely inside FFmpeg (no Python frame loop): NVDEC -> CPU NV12 crop driven by an `sendcmd` table generated from the camera CSV -> NVENC. Requires that the planned crops never wrap the 360 seam, which is true whenever `match_rect` is bounded inside `[0, frame_w]`. Use `--no-render-direct-ffmpeg` to fall back to the legacy Python crop/resize/write loop.
- `--async-read` and `--read-queue-size 4` overlap decoding with detection.
- `--reader` controls the live/Python-loop reader only (default `cv2`). The analysis pass uses NVDEC unconditionally when `--analyze-scale<1`. Avoid `--reader ffmpeg-cuda` when running the legacy Python render loop on Windows: piping 8K BGR frames between two ffmpeg subprocesses and Python back-pressures the OS pipe buffer.

### Tune Camera Motion Without Rerunning YOLO

Analyze once:

```powershell
.\.venv\Scripts\python.exe .\ball_tracker_360_fast.py .\0508.mp4 `
  --config .\match_setup.json `
  --weights .\soccer_ball.pt `
  --ball-class 0 `
  --analyze-only `
  --analysis-csv .\match_analysis.csv `
  --camera-csv .\match_camera.csv
```

Re-plan camera motion from the existing analysis:

```powershell
.\.venv\Scripts\python.exe .\ball_tracker_360_fast.py .\0508.mp4 `
  --config .\match_setup.json `
  --plan-from-analysis-csv .\match_analysis.csv `
  --camera-csv .\match_camera_smoother.csv `
  --lookahead-sec 1.8 `
  --smooth-sec 1.6
```

Render from the planned camera path (uses the fast direct-FFmpeg path by default):

```powershell
.\.venv\Scripts\python.exe .\ball_tracker_360_fast.py .\0508.mp4 `
  --config .\match_setup.json `
  --output .\match_smoother_4k.mp4 `
  --render-from-camera-csv .\match_camera_smoother.csv
```

## Fine-Tuning Workflow

Extract frames from your footage:

```powershell
mkdir .\datasets\ball_0508\raw_frames
ffmpeg -y -i .\0508.mp4 `
  -vf "fps=1/4,crop=3930:2210:1775:1459" `
  -q:v 2 .\datasets\ball_0508\raw_frames\frame_%06d.jpg
```

Auto-label with the current detector:

```powershell
.\.venv\Scripts\python.exe .\prelabel_ball_dataset.py `
  --frames .\datasets\ball_0508\raw_frames `
  --out .\datasets\ball_0508 `
  --weights .\soccer_ball.pt `
  --class-id 0 `
  --conf 0.10 `
  --review-conf 0.35 `
  --imgsz 1280 `
  --device 0 `
  --overwrite `
  --preview review `
  --half
```

Review/fix missing or low-confidence labels:

```powershell
.\.venv\Scripts\python.exe .\review_ball_labels.py `
  --dataset .\datasets\ball_0508 `
  --statuses empty,low_conf
```

Train:

```powershell
.\.venv\Scripts\yolo.exe detect train `
  model=.\soccer_ball.pt `
  data=.\datasets\ball_0508\data.yaml `
  imgsz=1280 `
  epochs=80 `
  batch=4 `
  device=0 `
  workers=4 `
  patience=20 `
  cache=disk `
  project=.\runs\ball_finetune `
  name=0508_ball_v1
```

Use the trained model:

```powershell
--weights .\runs\ball_finetune\0508_ball_v1\weights\best.pt --ball-class 0
```

## Important Flags

- `--match_rect` is stored in the setup JSON; all detections and camera crops are constrained to it.
- `--detect-every 2` is a good speed/quality default.
- `--detect-width 0` keeps full detector detail for tiny balls.
- `--async-read` overlaps video decode with processing.
- `--two-pass` enables future-aware camera planning.
- `--lookahead-sec` controls anticipation.
- `--smooth-sec` controls centered future/past smoothing of the ball/target path.
- `--camera-smooth-sec 0.4` is a final low-pass on `cam_x/cam_y/cam_w` after the spring physics. Wipes out per-frame micro-jitter from detection noise and the 2-source-pixel snap that `--analyze-scale<1` introduces. Set to `0` to disable.
- `--sendcmd-hysteresis-px 2` only emits a new direct-FFmpeg crop coord when it differs from the last emitted value by more than this many source pixels. Eliminates DC-bias chatter near the NV12 even-pixel grid; raise to 3-4 if you still see micro-shake.

## Notes

The renderer is designed for offline processing. It intentionally uses future frames in two-pass mode, which can make the virtual camera behave more like a calm broadcast operator than a live reactive tracker.
