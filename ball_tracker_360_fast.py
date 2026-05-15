#!/usr/bin/env python3
"""
Faster DJI Osmo 360 soccer ball auto-reframe renderer.

Main performance changes vs the original script:
- Optional ROI YOLO detection between full-frame scans.
- Optional detector pre-resize before YOLO.
- FP16 CUDA inference when available.
- FFmpeg/NVENC output by default when available.
- Async writer queue so encoding overlaps with the next frame's work.
- Correct frame-based timeout when --detect-every > 1.
"""

from __future__ import annotations

import argparse
import base64
import copy
import csv
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

try:
    import torch
except Exception:  # torch is normally installed with ultralytics, but keep CPU-only installs safe.
    torch = None


# --- CONFIGURATION ---
MODEL_FILE = "yolo11m.pt"
DEFAULT_OUTPUT_SIZE = (3840, 2160)

# Physics tuning
SPRING_TENSION = 0.015
SPRING_FRICTION = 0.85
ZOOM_TENSION = 0.02
ZOOM_FRICTION = 0.85
RETURN_TIMEOUT = 5.0


def add_bool_arg(parser: argparse.ArgumentParser, name: str, default: bool, help_text: str) -> None:
    """Add --foo / --no-foo without requiring argparse.BooleanOptionalAction."""
    dest = name.replace("-", "_")
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument(f"--{name}", dest=dest, action="store_true", help=help_text)
    group.add_argument(f"--no-{name}", dest=dest, action="store_false", help=f"Disable: {help_text}")
    parser.set_defaults(**{dest: default})


def parse_size(value: str) -> Tuple[int, int]:
    value = value.lower().replace(" ", "")
    if "x" not in value:
        raise argparse.ArgumentTypeError("Use WIDTHxHEIGHT, e.g. 3840x2160 or 1920x1080")
    w_str, h_str = value.split("x", 1)
    try:
        w, h = int(w_str), int(h_str)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Output size must be integers, e.g. 3840x2160") from exc
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError("Output size must be positive")
    return w, h


# --- ARGUMENTS ---
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fast 360 soccer auto-reframe renderer")
    parser.add_argument("input_video", help="Path to input video")
    parser.add_argument("--setup", action="store_true",
                        help="Run the match-area/ball-sample setup wizard, save --config, then exit")
    parser.add_argument("--output", default=None, help="Output video path")
    parser.add_argument("--duration", type=float, default=None, help="Only render the first N seconds")
    parser.add_argument("--config", default=None,
                        help="Optional setup JSON with match_rect/home_rect and ball sample")
    parser.add_argument("--output-size", type=parse_size, default=DEFAULT_OUTPUT_SIZE,
                        help="Output size as WIDTHxHEIGHT. Use 1920x1080 for much faster 1080p output.")

    # Detector settings
    parser.add_argument("--weights", default=MODEL_FILE,
                        help="YOLO weights. For max speed, use a TensorRT .engine exported at your --imgsz.")
    parser.add_argument("--ball-class", type=int, default=32,
                        help="Ball class id: 32 for COCO sports ball, 0 for many soccer_ball.pt models")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--imgsz", type=int, default=1280, help="YOLO inference size")
    parser.add_argument("--device", default="0", help="YOLO device, e.g. 0, cuda:0, or cpu")
    parser.add_argument("--detect-every", type=int, default=2,
                        help="Run YOLO every N frames and coast between detections. 2 or 3 is usually much faster.")
    parser.add_argument("--detect-width", type=int, default=1920,
                        help="Resize detection region to this width before YOLO. 0 disables pre-resize.")
    parser.add_argument("--max-det", type=int, default=8, help="Max detections from YOLO before selecting best ball")
    add_bool_arg(parser, "half", True, "Use FP16 inference on CUDA")
    add_bool_arg(parser, "warmup", True, "Warm up the detector once before rendering")
    add_bool_arg(parser, "template-score", True,
                 "Use the setup ball sample as a visual tie-breaker for YOLO ball candidates")
    parser.add_argument("--template-weight", type=float, default=0.20,
                        help="How strongly the selected ball sample re-ranks YOLO candidates")

    # ROI detector settings
    add_bool_arg(parser, "roi-detect", True,
                 "Use a smaller region around the last known ball/camera between full-frame scans")
    parser.add_argument("--roi-scale", type=float, default=1.60,
                        help="ROI width = current camera crop width * this value")
    parser.add_argument("--roi-min-width", type=int, default=1920,
                        help="Smallest ROI width when ROI detection is active")
    parser.add_argument("--fullscan-every", type=int, default=30,
                        help="Force full-frame detection every N detection attempts; 0 disables periodic full scans")
    parser.add_argument("--roi-max-misses", type=int, default=3,
                        help="After this many ROI misses, force a full-frame scan on the next detection attempt")

    # Fallback tracking when the ball detector loses the ball.
    add_bool_arg(parser, "motion-fallback", True,
                 "When the ball is lost, follow the main moving-player cluster inside match_rect")
    parser.add_argument("--fallback-after-frames", type=int, default=8,
                        help="Use player-cluster fallback after this many frames without a ball")
    parser.add_argument("--motion-width", type=int, default=960,
                        help="Downscaled width used for motion/player-cluster fallback")
    parser.add_argument("--motion-thresh", type=int, default=20,
                        help="Frame-difference threshold for motion/player-cluster fallback")
    parser.add_argument("--motion-min-area-frac", type=float, default=0.00035,
                        help="Minimum moving blob area as a fraction of the downscaled match area")
    parser.add_argument("--motion-top-components", type=int, default=8,
                        help="Number of largest moving blobs used to estimate the player cluster")
    parser.add_argument("--motion-hold-frames", type=int, default=30,
                        help="Keep using the last player-cluster fallback this many frames")

    # Offline planning / two-pass rendering.
    parser.add_argument("--analysis-csv", default=None,
                        help="CSV path for detection/motion timeline. Used by --analyze-only or --two-pass")
    parser.add_argument("--camera-csv", default=None,
                        help="CSV path for planned camera path. Written by --analyze-only/--two-pass")
    parser.add_argument("--analyze-only", action="store_true",
                        help="Run detection/motion analysis and camera planning, then exit without rendering")
    parser.add_argument("--two-pass", action="store_true",
                        help="Analyze the full clip, plan a future-aware camera path, then render from that path")
    parser.add_argument("--render-from-camera-csv", default=None,
                        help="Skip detection and render using a previously planned camera CSV")
    parser.add_argument("--plan-from-analysis-csv", default=None,
                        help="Skip detection/rendering and make a new camera CSV from an existing analysis CSV")
    parser.add_argument("--lookahead-sec", type=float, default=1.25,
                        help="How far into the future the offline camera planner anticipates")
    parser.add_argument("--lookahead-weight", type=float, default=0.45,
                        help="0..1 blend between current smoothed target and future lookahead target")
    parser.add_argument("--smooth-sec", type=float, default=1.2,
                        help="Centered smoothing window for target path, in seconds")
    parser.add_argument("--gap-fill-sec", type=float, default=3.0,
                        help="Interpolate ball/motion gaps up to this many seconds; longer gaps return home")
    parser.add_argument("--camera-ease-sec", type=float, default=0.75,
                        help="Planner time constant for camera center easing")
    parser.add_argument("--zoom-ease-sec", type=float, default=1.0,
                        help="Planner time constant for zoom easing")
    parser.add_argument("--camera-max-speed-px-s", type=float, default=1800.0,
                        help="Max planned camera center speed in source pixels/sec; 0 disables")
    parser.add_argument("--camera-max-accel-px-s2", type=float, default=3600.0,
                        help="Max planned camera center acceleration in source pixels/sec^2; 0 disables")
    parser.add_argument("--zoom-max-speed-px-s", type=float, default=1400.0,
                        help="Max planned zoom-width speed in source pixels/sec; 0 disables")
    parser.add_argument("--zoom-max-accel-px-s2", type=float, default=2800.0,
                        help="Max planned zoom-width acceleration in source pixels/sec^2; 0 disables")
    parser.add_argument("--camera-smooth-sec", type=float, default=0.6,
                        help="Final low-pass Gaussian (centered) applied to cam_x/cam_y after "
                             "the spring physics. Wipes out per-frame micro-jitter from detection "
                             "noise and the 2-px snap caused by --analyze-scale<1. 0 disables.")
    parser.add_argument("--zoom-smooth-sec", type=float, default=1.2,
                        help="Final low-pass Gaussian applied to cam_w (zoom). Kept independent "
                             "from --camera-smooth-sec because zoom 'breathing' is the most visible "
                             "form of micro-shake after the GPU rescale to output size. Use at "
                             "least 2x your --camera-smooth-sec.")
    parser.add_argument("--sendcmd-hysteresis-px", type=int, default=0,
                        help="When writing the direct-ffmpeg sendcmd, only emit a new crop x/y "
                             "if it differs from the last emitted by more than this many source "
                             "pixels. 0 = emit every frame (smoothest pans, relies on "
                             "--camera-smooth-sec and scale_cuda's lanczos to kill residual "
                             "shake). Raise to 2-4 only if you see chatter when fully still.")
    parser.add_argument("--sendcmd-zoom-hysteresis-px", type=int, default=4,
                        help="Same idea as --sendcmd-hysteresis-px but for the crop width/height "
                             "(zoom). Zoom changes are slow, so a small dead-band here is fine "
                             "and prevents zoom 'breathing'. Raise to 6-8 to suppress more.")

    # Encoding / IO
    parser.add_argument("--encoder", choices=["auto", "ffmpeg", "cv2"], default="auto",
                        help="auto prefers FFmpeg; cv2 keeps old behavior")
    add_bool_arg(parser, "gpu-encode", True, "Use NVENC when FFmpeg supports it")
    parser.add_argument("--video-codec", default=None,
                        help="ffmpeg video codec override, e.g. h264_nvenc, hevc_nvenc, libx264")
    parser.add_argument("--nvenc-preset", default="p4",
                        help="NVENC preset p1 fastest ... p7 slowest/best. p4 is a good speed/quality default.")
    parser.add_argument("--cq", type=int, default=23, help="NVENC quality, lower is better/larger")
    parser.add_argument("--crf", type=int, default=23, help="libx264 quality, lower is better/larger")
    add_bool_arg(parser, "async-write", True, "Overlap video encoding with processing using a writer thread")
    parser.add_argument("--queue-size", type=int, default=4, help="Async writer frame queue size")
    parser.add_argument("--cv-threads", type=int, default=0,
                        help="OpenCV thread count. 0 lets OpenCV choose; try 8 or 16 on a 13900K if resizing is slow.")
    parser.add_argument("--reader", choices=["cv2", "ffmpeg", "ffmpeg-cuda"], default="cv2",
                        help="Frame reader for the live/Python render loop. "
                             "ffmpeg-cuda uses NVDEC but can stall in Python paths that also pipe "
                             "raw frames to an NVENC writer subprocess (Windows pipe back-pressure). "
                             "The analysis pass forces ffmpeg-cuda internally when --analyze-scale<1, "
                             "and the recommended render path is --render-direct-ffmpeg, which "
                             "bypasses Python entirely.")
    add_bool_arg(parser, "async-read", True, "Decode/read frames on a background thread")
    parser.add_argument("--read-queue-size", type=int, default=4, help="Async reader frame queue size")
    parser.add_argument("--progress-every", type=int, default=60, help="Print progress every N frames")

    # GPU-only fast paths
    parser.add_argument("--analyze-scale", type=float, default=0.5,
                        help="Decode scale for the analysis pass (0<s<=1). 0.5 halves decode bandwidth "
                             "without affecting detection quality at imgsz=1280. Requires ffmpeg.")
    add_bool_arg(parser, "render-direct-ffmpeg", True,
                 "Render the planned camera path via a single NVDEC->sendcmd-crop->NVENC ffmpeg "
                 "pipeline. Assumes the planned crops never wrap the 360 seam (true when match_rect "
                 "is fully bounded inside [0, frame_w]).")
    add_bool_arg(parser, "profile-cuda-sync", False,
                 "Insert torch.cuda.synchronize() after each detection. Makes profiling timings "
                 "accurate at the cost of GPU pipeline overlap. Off by default for max throughput.")
    return parser


# --- HELPER FUNCTIONS ---
def has_cuda_device(device: str) -> bool:
    if torch is None or not torch.cuda.is_available():
        return False
    return str(device).lower() not in {"cpu", "mps"}


def setup_torch_for_speed(device: str) -> None:
    if torch is None:
        return
    if has_cuda_device(device):
        try:
            torch.backends.cudnn.benchmark = True
        except Exception:
            pass
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        except Exception:
            pass
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass


def ffmpeg_exists() -> bool:
    return shutil.which("ffmpeg") is not None


def ffmpeg_encoder_available(codec: str) -> bool:
    if not ffmpeg_exists():
        return False
    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
    except Exception:
        return False
    return codec in proc.stdout


def get_shortest_delta(current: float, target: float, total_width: int) -> float:
    delta = target - current
    if delta > total_width / 2:
        delta -= total_width
    elif delta < -total_width / 2:
        delta += total_width
    return delta


def get_seamless_crop_with_origin(
    frame: np.ndarray,
    center_x: float,
    center_y: float,
    crop_w: float,
    crop_h: float,
    img_w: int,
    img_h: int,
) -> Tuple[np.ndarray, int, int]:
    """Return equirect crop plus global origin. Horizontal crop wraps around the 360 seam."""
    c_w = int(round(crop_w))
    c_h = int(round(crop_h))
    c_w = max(10, min(img_w, c_w))
    c_h = max(10, min(img_h, c_h))

    x0 = int(round(center_x - c_w / 2))
    y0 = int(round(center_y - c_h / 2))
    y0 = max(0, min(y0, img_h - c_h))

    # Fast path: full width crop never needs wrapping work.
    if c_w == img_w:
        return frame[y0:y0 + c_h, 0:img_w], 0, y0

    x_mod = x0 % img_w
    if x_mod + c_w <= img_w:
        crop = frame[y0:y0 + c_h, x_mod:x_mod + c_w]
    else:
        right_w = img_w - x_mod
        left_w = c_w - right_w
        part1 = frame[y0:y0 + c_h, x_mod:img_w]
        part2 = frame[y0:y0 + c_h, 0:left_w]
        crop = np.concatenate((part1, part2), axis=1)
    return crop, x0, y0


def get_seamless_crop(
    frame: np.ndarray,
    center_x: float,
    center_y: float,
    crop_w: float,
    crop_h: float,
    img_w: int,
    img_h: int,
) -> np.ndarray:
    crop, _, _ = get_seamless_crop_with_origin(frame, center_x, center_y, crop_w, crop_h, img_w, img_h)
    return crop


def resize_for_detector(img: np.ndarray, detect_width: int) -> Tuple[np.ndarray, float, float]:
    """Return detector image and coordinate scale factors back to the original region."""
    if detect_width <= 0 or img.shape[1] <= detect_width:
        return img, 1.0, 1.0
    scale = detect_width / float(img.shape[1])
    det_h = max(32, int(round(img.shape[0] * scale)))
    det_img = cv2.resize(img, (detect_width, det_h), interpolation=cv2.INTER_AREA)
    return det_img, img.shape[1] / float(det_img.shape[1]), img.shape[0] / float(det_img.shape[0])


def normalize_rect(rect: dict[str, Any], frame_w: int, frame_h: int) -> dict[str, float]:
    x1 = float(rect.get("x1", 0.0))
    y1 = float(rect.get("y1", 0.0))
    x2 = float(rect.get("x2", frame_w))
    y2 = float(rect.get("y2", frame_h))
    lo_x, hi_x = sorted((x1, x2))
    lo_y, hi_y = sorted((y1, y2))
    lo_x = float(np.clip(lo_x, 0.0, max(1.0, frame_w - 1.0)))
    hi_x = float(np.clip(hi_x, lo_x + 1.0, float(frame_w)))
    lo_y = float(np.clip(lo_y, 0.0, max(1.0, frame_h - 1.0)))
    hi_y = float(np.clip(hi_y, lo_y + 1.0, float(frame_h)))
    return {"x1": lo_x, "y1": lo_y, "x2": hi_x, "y2": hi_y}


def rect_center(rect: dict[str, float]) -> Tuple[float, float]:
    return 0.5 * (rect["x1"] + rect["x2"]), 0.5 * (rect["y1"] + rect["y2"])


def crop_rect_with_origin(frame: np.ndarray, rect: dict[str, float]) -> Tuple[np.ndarray, int, int]:
    h, w = frame.shape[:2]
    safe = normalize_rect(rect, w, h)
    x1 = int(math.floor(safe["x1"]))
    y1 = int(math.floor(safe["y1"]))
    x2 = int(math.ceil(safe["x2"]))
    y2 = int(math.ceil(safe["y2"]))
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(x1 + 1, min(w, x2))
    y2 = max(y1 + 1, min(h, y2))
    return frame[y1:y2, x1:x2], x1, y1


def clamp_point_to_rect(x: float, y: float, rect: dict[str, float]) -> Tuple[float, float]:
    return (
        float(np.clip(x, rect["x1"], rect["x2"])),
        float(np.clip(y, rect["y1"], rect["y2"])),
    )


def clamp_crop_to_match_rect(
    center_x: float,
    center_y: float,
    crop_w: float,
    match_rect: dict[str, float],
    aspect: float,
) -> Tuple[float, float, float]:
    rect_w = max(1.0, match_rect["x2"] - match_rect["x1"])
    rect_h = max(1.0, match_rect["y2"] - match_rect["y1"])
    crop_w = min(float(crop_w), rect_w, rect_h * aspect)
    crop_w = max(64.0, crop_w)
    crop_h = crop_w / aspect

    min_x = match_rect["x1"] + crop_w / 2.0
    max_x = match_rect["x2"] - crop_w / 2.0
    min_y = match_rect["y1"] + crop_h / 2.0
    max_y = match_rect["y2"] - crop_h / 2.0
    if min_x > max_x:
        center_x = 0.5 * (match_rect["x1"] + match_rect["x2"])
    else:
        center_x = float(np.clip(center_x, min_x, max_x))
    if min_y > max_y:
        center_y = 0.5 * (match_rect["y1"] + match_rect["y2"])
    else:
        center_y = float(np.clip(center_y, min_y, max_y))
    return center_x, center_y, crop_w


def compute_ball_hist(img: np.ndarray) -> Optional[np.ndarray]:
    if img is None or img.size == 0 or img.shape[0] < 2 or img.shape[1] < 2:
        return None
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0.0, 1.0, cv2.NORM_MINMAX)
    return hist.astype(np.float32)


def decode_ball_template(sample: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    if not sample or not sample.get("template_png"):
        return None
    try:
        raw = base64.b64decode(sample["template_png"])
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None
    hist = compute_ball_hist(img)
    if hist is None:
        return None
    return {"image": img, "hist": hist}


def encode_ball_sample(frame: np.ndarray, rect: dict[str, float]) -> Optional[dict[str, Any]]:
    crop, _, _ = crop_rect_with_origin(frame, rect)
    if crop.size == 0:
        return None
    ok, encoded = cv2.imencode(".png", crop)
    if not ok:
        return None
    safe = normalize_rect(rect, frame.shape[1], frame.shape[0])
    return {
        "x1": safe["x1"],
        "y1": safe["y1"],
        "x2": safe["x2"],
        "y2": safe["y2"],
        "template_png": base64.b64encode(encoded.tobytes()).decode("ascii"),
    }


def candidate_ball_similarity(
    region: np.ndarray,
    local_box: Tuple[float, float, float, float],
    ball_template: Optional[dict[str, Any]],
) -> float:
    if ball_template is None or ball_template.get("hist") is None:
        return 0.0
    x1, y1, x2, y2 = local_box
    bw = max(2.0, x2 - x1)
    bh = max(2.0, y2 - y1)
    margin = 0.75
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    rx1 = int(max(0, math.floor(cx - bw * (0.5 + margin))))
    ry1 = int(max(0, math.floor(cy - bh * (0.5 + margin))))
    rx2 = int(min(region.shape[1], math.ceil(cx + bw * (0.5 + margin))))
    ry2 = int(min(region.shape[0], math.ceil(cy + bh * (0.5 + margin))))
    crop = region[ry1:ry2, rx1:rx2]
    hist = compute_ball_hist(crop)
    if hist is None:
        return 0.0
    corr = cv2.compareHist(hist, ball_template["hist"], cv2.HISTCMP_CORREL)
    if not np.isfinite(corr):
        return 0.0
    return float(np.clip((corr + 1.0) * 0.5, 0.0, 1.0))


def detect_motion_cluster(
    frame: np.ndarray,
    prev_gray: Optional[np.ndarray],
    match_rect: dict[str, float],
    args: argparse.Namespace,
) -> Tuple[Optional["Detection"], np.ndarray]:
    crop, origin_x, origin_y = crop_rect_with_origin(frame, match_rect)
    if crop.size == 0:
        gray = np.zeros((1, 1), dtype=np.uint8)
        return None, gray

    motion_width = max(160, int(args.motion_width))
    if crop.shape[1] > motion_width:
        scale = motion_width / float(crop.shape[1])
        small_h = max(90, int(round(crop.shape[0] * scale)))
        small = cv2.resize(crop, (motion_width, small_h), interpolation=cv2.INTER_AREA)
    else:
        small = crop
        scale = 1.0

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    if prev_gray is None or prev_gray.shape != gray.shape:
        return None, gray

    diff = cv2.absdiff(gray, prev_gray)
    _, mask = cv2.threshold(diff, int(args.motion_thresh), 255, cv2.THRESH_BINARY)
    kernel = np.ones((5, 5), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(20.0, float(args.motion_min_area_frac) * gray.shape[0] * gray.shape[1])
    components = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if area < min_area:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] <= 0:
            continue
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        components.append((area, cx, cy))

    if not components:
        return None, gray

    components.sort(reverse=True, key=lambda item: item[0])
    components = components[:max(1, int(args.motion_top_components))]
    total = sum(item[0] for item in components)
    cx = sum(area * x for area, x, _ in components) / total
    cy = sum(area * y for area, _, y in components) / total
    global_x = origin_x + (cx / scale)
    global_y = origin_y + (cy / scale)
    return Detection(global_x, global_y, 0.0, "motion"), gray


@dataclass
class Detection:
    x: float
    y: float
    conf: float
    source: str


def tensor_item(value: Any) -> float:
    try:
        return float(value.item())
    except Exception:
        return float(value)


def detect_ball(
    model: YOLO,
    region: np.ndarray,
    origin_x: int,
    origin_y: int,
    frame_w: int,
    args: argparse.Namespace,
    use_half: bool,
    source_name: str,
    ball_template: Optional[dict[str, Any]] = None,
    allowed_rect: Optional[dict[str, float]] = None,
) -> Optional[Detection]:
    det_img, sx, sy = resize_for_detector(region, args.detect_width)
    results = model.predict(
        det_img,
        classes=[args.ball_class],
        conf=args.conf,
        device=args.device,
        verbose=False,
        imgsz=args.imgsz,
        half=use_half,
        max_det=args.max_det,
    )

    if not results or len(results[0].boxes) == 0:
        return None

    boxes = results[0].boxes
    best_score = -1.0
    best_conf = 0.0
    best_global_xy: Optional[Tuple[float, float]] = None
    for idx in range(len(boxes)):
        conf = tensor_item(boxes.conf[idx])
        xyxy = boxes.xyxy[idx]
        xywh = boxes.xywh[idx]
        try:
            x1, y1, x2, y2 = xyxy.detach().cpu().numpy().tolist()
            bx, by, bw, bh = xywh.detach().cpu().numpy().tolist()
        except Exception:
            x1, y1, x2, y2 = np.asarray(xyxy).tolist()
            bx, by, bw, bh = np.asarray(xywh).tolist()

        local_box = (x1 * sx, y1 * sy, x2 * sx, y2 * sy)
        local_x = bx * sx
        local_y = by * sy
        global_x = origin_x + local_x
        global_y = origin_y + local_y
        if allowed_rect is None:
            global_x = global_x % frame_w
        elif not (
            allowed_rect["x1"] <= global_x <= allowed_rect["x2"]
            and allowed_rect["y1"] <= global_y <= allowed_rect["y2"]
        ):
            continue

        template_score = 0.0
        if args.template_score and ball_template is not None:
            template_score = candidate_ball_similarity(region, local_box, ball_template)
        score = conf + (float(args.template_weight) * template_score)
        if score > best_score:
            best_score = score
            best_conf = conf
            best_global_xy = (global_x, global_y)

    if best_global_xy is None:
        return None

    return Detection(best_global_xy[0], best_global_xy[1], best_conf, source_name)


def should_use_fullscan(
    frame_idx: int,
    detection_attempts: int,
    frames_since_seen: int,
    timeout_frames: int,
    roi_misses: int,
    args: argparse.Namespace,
) -> bool:
    if not args.roi_detect:
        return True
    if frame_idx == 0 or detection_attempts == 0:
        return True
    if frames_since_seen >= timeout_frames:
        return True
    if args.roi_max_misses >= 0 and roi_misses >= args.roi_max_misses:
        return True
    if args.fullscan_every > 0 and detection_attempts % args.fullscan_every == 0:
        return True
    return False


def choose_roi(
    frame: np.ndarray,
    center_x: float,
    center_y: float,
    cam_w: float,
    args: argparse.Namespace,
    frame_w: int,
    frame_h: int,
    match_rect: Optional[dict[str, float]] = None,
) -> Tuple[np.ndarray, int, int]:
    bounds = match_rect if match_rect is not None else {
        "x1": 0.0, "y1": 0.0, "x2": float(frame_w), "y2": float(frame_h)
    }
    roi_w = max(float(args.roi_min_width), cam_w * float(args.roi_scale))
    roi_w = min(float(frame_w), bounds["x2"] - bounds["x1"], roi_w)
    roi_h = min(float(frame_h), bounds["y2"] - bounds["y1"], roi_w * 9.0 / 16.0)
    min_x = bounds["x1"] + roi_w / 2.0
    max_x = bounds["x2"] - roi_w / 2.0
    min_y = bounds["y1"] + roi_h / 2.0
    max_y = bounds["y2"] - roi_h / 2.0
    if min_x <= max_x:
        center_x = float(np.clip(center_x, min_x, max_x))
    else:
        center_x = 0.5 * (bounds["x1"] + bounds["x2"])
    if min_y <= max_y:
        center_y = float(np.clip(center_y, min_y, max_y))
    else:
        center_y = 0.5 * (bounds["y1"] + bounds["y2"])
    roi_rect = {
        "x1": center_x - roi_w / 2.0,
        "y1": center_y - roi_h / 2.0,
        "x2": center_x + roi_w / 2.0,
        "y2": center_y + roi_h / 2.0,
    }
    return crop_rect_with_origin(frame, roi_rect)


class FFmpegWriter:
    def __init__(
        self,
        output_path: str,
        input_path: str,
        fps: float,
        output_size: Tuple[int, int],
        use_gpu: bool = True,
        codec: Optional[str] = None,
        nvenc_preset: str = "p4",
        cq: int = 23,
        crf: int = 23,
    ) -> None:
        if not ffmpeg_exists():
            raise RuntimeError("ffmpeg not found in PATH")

        out_w, out_h = output_size
        if codec is None:
            codec = "h264_nvenc" if use_gpu and ffmpeg_encoder_available("h264_nvenc") else "libx264"

        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{out_w}x{out_h}", "-pix_fmt", "bgr24", "-r", f"{fps:.6f}",
            "-i", "-",
            "-i", input_path,
            "-map", "0:v:0", "-map", "1:a:0?",
        ]

        if codec in {"h264_nvenc", "hevc_nvenc", "av1_nvenc"}:
            cmd += [
                "-c:v", codec,
                "-preset", nvenc_preset,
                "-rc", "vbr",
                "-cq", str(cq),
                "-b:v", "0",
            ]
        elif codec == "libx264":
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf)]
        else:
            cmd += ["-c:v", codec]

        cmd += ["-pix_fmt", "yuv420p", "-c:a", "copy", "-shortest", "-movflags", "+faststart", output_path]
        self.cmd = cmd
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        if self.proc.stdin is None:
            raise RuntimeError("ffmpeg stdin is closed")
        try:
            self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        except BrokenPipeError as exc:
            raise RuntimeError("ffmpeg writer closed unexpectedly") from exc

    def release(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        rc = self.proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with code {rc}. Command was: {' '.join(self.cmd)}")


class CV2Writer:
    def __init__(self, output_path: str, fps: float, output_size: Tuple[int, int]) -> None:
        self.output_path = output_path
        self.writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, output_size)
        if not self.writer.isOpened():
            raise RuntimeError(f"Could not open cv2 VideoWriter for {output_path}")

    def write(self, frame: np.ndarray) -> None:
        self.writer.write(frame)

    def release(self) -> None:
        self.writer.release()


class AsyncWriter:
    def __init__(self, writer: Any, max_queue: int = 4) -> None:
        self.writer = writer
        self.queue: "queue.Queue[Optional[np.ndarray]]" = queue.Queue(maxsize=max(1, max_queue))
        self.error: Optional[BaseException] = None
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while True:
            frame = self.queue.get()
            if frame is None:
                return
            try:
                self.writer.write(frame)
            except BaseException as exc:  # noqa: BLE001 - preserve writer failure for main thread
                self.error = exc
                return

    def write(self, frame: np.ndarray) -> None:
        if self.error:
            raise RuntimeError("Async video writer failed") from self.error
        self.queue.put(np.ascontiguousarray(frame))

    def release(self) -> None:
        if not self.error:
            self.queue.put(None)
            self.thread.join()
        self.writer.release()
        if self.error:
            raise RuntimeError("Async video writer failed") from self.error


class CV2Reader:
    def __init__(self, input_path: str) -> None:
        self.cap = cv2.VideoCapture(input_path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open '{input_path}'")
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        except Exception:
            pass

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        return self.cap.read()

    def release(self) -> None:
        self.cap.release()


class FFmpegRawReader:
    def __init__(
        self,
        input_path: str,
        width: int,
        height: int,
        use_cuda: bool = False,
        vf: Optional[str] = None,
    ) -> None:
        if not ffmpeg_exists():
            raise RuntimeError("ffmpeg not found in PATH")
        self.width = int(width)
        self.height = int(height)
        self.frame_bytes = self.width * self.height * 3
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
        if use_cuda:
            # When we have a CUDA filter chain (vf with scale_cuda), keep frames in GPU
            # memory between decode and the first filter to avoid an extra download.
            if vf and "scale_cuda" in vf:
                cmd += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"]
            else:
                cmd += ["-hwaccel", "cuda"]
        cmd += [
            "-i", input_path,
            "-map", "0:v:0",
            "-an", "-sn",
        ]
        if vf:
            cmd += ["-vf", vf]
        cmd += [
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "pipe:1",
        ]
        self.cmd = cmd
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self.proc.stdout is None:
            return False, None
        raw = self.proc.stdout.read(self.frame_bytes)
        if len(raw) != self.frame_bytes:
            return False, None
        frame = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 3))
        return True, frame

    def release(self) -> None:
        if self.proc.stdout:
            try:
                self.proc.stdout.close()
            except Exception:
                pass
        if self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()
        if self.proc.stderr:
            try:
                err = self.proc.stderr.read().decode("utf-8", errors="replace").strip()
                if err:
                    print(f"ffmpeg reader stderr: {err}")
            except Exception:
                pass


class AsyncReader:
    def __init__(self, reader: Any, max_queue: int = 2) -> None:
        self.reader = reader
        self.queue: "queue.Queue[Tuple[bool, Optional[np.ndarray]]]" = queue.Queue(maxsize=max(1, max_queue))
        self.stop = threading.Event()
        self.error: Optional[BaseException] = None
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        try:
            while not self.stop.is_set():
                item = self.reader.read()
                while not self.stop.is_set():
                    try:
                        self.queue.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                if not item[0]:
                    break
        except BaseException as exc:  # noqa: BLE001 - preserve reader failure for main thread
            if self.stop.is_set():
                return
            self.error = exc
            while not self.stop.is_set():
                try:
                    self.queue.put((False, None), timeout=0.1)
                    break
                except queue.Full:
                    continue

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self.error:
            raise RuntimeError("Async video reader failed") from self.error
        item = self.queue.get()
        if self.error:
            raise RuntimeError("Async video reader failed") from self.error
        return item

    def release(self) -> None:
        self.stop.set()
        self.reader.release()
        self.thread.join(timeout=2)


def default_sidecar_path(output_path: str, suffix: str) -> str:
    base, _ = os.path.splitext(output_path)
    return f"{base}_{suffix}.csv"


def open_frame_reader(args: argparse.Namespace, input_video: str, width: int, height: int) -> Any:
    if args.reader == "cv2":
        reader_impl = CV2Reader(input_video)
    elif args.reader == "ffmpeg":
        reader_impl = FFmpegRawReader(input_video, width, height, use_cuda=False)
    else:
        reader_impl = FFmpegRawReader(input_video, width, height, use_cuda=True)
    return AsyncReader(reader_impl, args.read_queue_size) if args.async_read else reader_impl


def open_scaled_frame_reader(
    args: argparse.Namespace,
    input_video: str,
    src_w: int,
    src_h: int,
    decode_scale: float,
) -> Tuple[Any, int, int, float]:
    """Open a reader that produces frames at `src * decode_scale` (rounded to even).

    Returns (reader, decode_w, decode_h, effective_scale). When ffmpeg-cuda is not
    available, falls back to the unscaled reader and returns scale=1.0.
    """
    if decode_scale >= 0.999:
        return open_frame_reader(args, input_video, src_w, src_h), src_w, src_h, 1.0

    decode_w = max(64, (int(round(src_w * decode_scale)) // 2) * 2)
    decode_h = max(64, (int(round(src_h * decode_scale)) // 2) * 2)
    effective_scale = decode_w / float(src_w)

    if not ffmpeg_exists():
        print("⚠️  analyze-scale requires ffmpeg in PATH; falling back to full-resolution decode")
        return open_frame_reader(args, input_video, src_w, src_h), src_w, src_h, 1.0

    vf = f"scale_cuda={decode_w}:{decode_h}:format=nv12,hwdownload,format=nv12,format=bgr24"
    reader_impl = FFmpegRawReader(input_video, decode_w, decode_h, use_cuda=True, vf=vf)
    reader = AsyncReader(reader_impl, args.read_queue_size) if args.async_read else reader_impl
    return reader, decode_w, decode_h, effective_scale


def escape_filter_path(path: str) -> str:
    """Escape a Windows path for inclusion in an ffmpeg filter argument."""
    p = path.replace("\\", "/")
    # The colon delimits filter args; escape it in the path.
    p = p.replace(":", "\\:")
    return p


def write_sendcmd_from_camera_csv(
    camera_csv_path: str,
    sendcmd_path: str,
    fps: float,
    max_frames: int = -1,
    hysteresis_px: int = 4,
    zoom_hysteresis_px: int = 8,
    frame_start: int = 0,
    frame_end: int = -1,
    time_shift: float = 0.0,
) -> int:
    """Convert a planned camera CSV into an FFmpeg sendcmd file that drives crop@cam.

    Each line is one sendcmd interval: "T cmd1, cmd2, cmd3;". Multiple commands at the
    same timestamp must be comma-separated on the same line — emitting them on separate
    lines with the same timestamp confuses sendcmd's parser at scale.

    NV12 requires even crop dimensions and offsets, so values are rounded to the nearest
    even pixel. `hysteresis_px` suppresses commands whose value moves less than the
    threshold from the last emitted value, so DC-bias near a 2-pixel grid boundary doesn't
    flip every frame.
    """
    n = 0
    seeded = False
    last_w = last_h = last_x = last_y = None
    with open(camera_csv_path, "r", newline="", encoding="utf-8") as src, \
         open(sendcmd_path, "w", encoding="utf-8") as dst:
        for row in csv.DictReader(src):
            try:
                frame_idx = int(float(row["frame"]))
                cam_x = float(row["cam_x"])
                cam_y = float(row["cam_y"])
                cam_w = float(row["cam_w"])
                cam_h = float(row.get("cam_h") or (cam_w * 9.0 / 16.0))
            except (KeyError, ValueError):
                continue
            if frame_idx < frame_start:
                continue
            if frame_end >= 0 and frame_idx >= frame_end:
                break
            w = max(2, (int(round(cam_w)) // 2) * 2)
            h = max(2, (int(round(cam_h)) // 2) * 2)
            x = int(round(cam_x - w / 2.0))
            y = int(round(cam_y - h / 2.0))
            x = max(0, (x // 2) * 2)
            y = max(0, (y // 2) * 2)

            if seeded:
                if abs(w - last_w) <= zoom_hysteresis_px:
                    w = last_w
                if abs(h - last_h) <= zoom_hysteresis_px:
                    h = last_h
                if abs(x - last_x) <= hysteresis_px:
                    x = last_x
                if abs(y - last_y) <= hysteresis_px:
                    y = last_y

            cmds: list[str] = []
            if w != last_w:
                cmds.append(f"crop@cam w {w}")
                last_w = w
            if h != last_h:
                cmds.append(f"crop@cam h {h}")
                last_h = h
            if x != last_x:
                cmds.append(f"crop@cam x {x}")
                last_x = x
            if y != last_y:
                cmds.append(f"crop@cam y {y}")
                last_y = y
            seeded = True

            if cmds:
                t = frame_idx / max(fps, 0.001) - time_shift
                if t < 0:
                    t = 0.0
                dst.write(f"{t:.6f} " + ", ".join(cmds) + ";\n")

            n += 1
            if 0 < max_frames <= n:
                break
    return n


def _build_chunk_ffmpeg_cmd(
    args: argparse.Namespace,
    input_video: str,
    chunk_output: str,
    sendcmd_path: str,
    seek_t: float,
    duration_t: float,
    init_w: int,
    init_h: int,
    init_x: int,
    init_y: int,
    out_w: int,
    out_h: int,
    codec: str,
    include_audio: bool,
) -> list[str]:
    f_arg = escape_filter_path(sendcmd_path)
    # interp_algo=lanczos applies a high-quality kernel at the downscale, which performs
    # sub-pixel filtering across frames. Without it (default = nearest), 2-source-pixel
    # crop hops become hard 2-pixel hops in the output - the main cause of "robotic" motion.
    filter_str = (
        "[0:v]scale_cuda=format=nv12,hwdownload,format=nv12,"
        f"sendcmd=f='{f_arg}',"
        f"crop@cam=w={init_w}:h={init_h}:x={init_x}:y={init_y}:exact=1,"
        "format=nv12,hwupload_cuda,"
        f"scale_cuda={out_w}:{out_h}:format=nv12:interp_algo=lanczos[v]"
    )
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
    ]
    if seek_t > 0:
        cmd += ["-ss", f"{seek_t:.6f}"]
    cmd += ["-i", input_video]
    if duration_t > 0:
        cmd += ["-t", f"{duration_t:.6f}"]
    cmd += ["-filter_complex", filter_str, "-map", "[v]"]
    if include_audio:
        cmd += ["-map", "0:a:0?", "-c:a", "copy"]
    else:
        cmd += ["-an"]
    if codec in {"h264_nvenc", "hevc_nvenc", "av1_nvenc"}:
        cmd += [
            "-c:v", codec, "-preset", args.nvenc_preset,
            "-rc", "vbr", "-cq", str(args.cq), "-b:v", "0",
        ]
    elif codec == "libx264":
        cmd += ["-c:v", codec, "-preset", "veryfast", "-crf", str(args.crf), "-pix_fmt", "yuv420p"]
    else:
        cmd += ["-c:v", codec]
    cmd += ["-movflags", "+faststart", chunk_output]
    return cmd


# FFmpeg's sendcmd parser starts dropping commands somewhere around 20k-50k entries.
# Chunk well below that to leave headroom for hysteresis variance.
DIRECT_FFMPEG_CHUNK_FRAMES = 7500


def render_direct_ffmpeg(
    args: argparse.Namespace,
    input_video: str,
    final_output_file: str,
    camera_csv: str,
    fps: float,
    render_frames: int,
    match_rect: dict[str, float],
) -> int:
    """Render the planned camera path with FFmpeg-only GPU pipelines (NVDEC->crop->NVENC).

    For long videos the full sendcmd file would exceed FFmpeg's parser limits, so the
    render is split into independent chunks and concatenated at the end. Assumes the
    planned crops never wrap the 360 seam (true when clamped to match_rect).
    """
    if not ffmpeg_exists():
        print("ffmpeg not in PATH; cannot use --render-direct-ffmpeg")
        return -1

    out_w, out_h = args.output_size
    out_w = (int(out_w) // 2) * 2
    out_h = (int(out_h) // 2) * 2

    init_w = max(2, (int(round(match_rect["x2"] - match_rect["x1"])) // 2) * 2)
    init_h = max(2, (int(round(match_rect["y2"] - match_rect["y1"])) // 2) * 2)
    init_x = max(0, (int(round(match_rect["x1"])) // 2) * 2)
    init_y = max(0, (int(round(match_rect["y1"])) // 2) * 2)

    codec = args.video_codec
    if codec is None:
        if args.gpu_encode and ffmpeg_encoder_available("h264_nvenc"):
            codec = "h264_nvenc"
        else:
            codec = "libx264"

    base = os.path.splitext(camera_csv)[0]
    total_frames = render_frames if render_frames < 10**12 else 10**9
    # Probe how many frames the CSV actually has (cheap: count rows).
    csv_frames = 0
    with open(camera_csv, "r", newline="", encoding="utf-8") as f:
        for _ in csv.DictReader(f):
            csv_frames += 1
    total_frames = min(total_frames, csv_frames)
    if total_frames == 0:
        print(f"No usable frames in {camera_csv}")
        return 1

    chunk_size = max(500, int(DIRECT_FFMPEG_CHUNK_FRAMES))
    chunks: list[tuple[int, int, str, str]] = []
    for c, f_start in enumerate(range(0, total_frames, chunk_size)):
        f_end = min(f_start + chunk_size, total_frames)
        sendcmd_path = f"{base}_sendcmd_{c:03d}.txt"
        chunk_out = f"{base}_chunk{c:03d}.mp4"
        chunks.append((f_start, f_end, sendcmd_path, chunk_out))

    print(
        f"Direct FFmpeg render: {total_frames} frame(s) in {len(chunks)} chunk(s) "
        f"of up to {chunk_size} frames ({chunk_size/fps:.1f}s each)"
    )

    t0 = time.perf_counter()
    for idx, (f_start, f_end, sendcmd_path, chunk_out) in enumerate(chunks):
        seek_t = f_start / max(fps, 0.001)
        duration_t = (f_end - f_start) / max(fps, 0.001)
        n_written = write_sendcmd_from_camera_csv(
            camera_csv, sendcmd_path, fps,
            hysteresis_px=max(0, int(args.sendcmd_hysteresis_px)),
            zoom_hysteresis_px=max(0, int(args.sendcmd_zoom_hysteresis_px)),
            frame_start=f_start,
            frame_end=f_end,
            time_shift=seek_t,
        )
        cmd = _build_chunk_ffmpeg_cmd(
            args, input_video, chunk_out, sendcmd_path,
            seek_t, duration_t,
            init_w, init_h, init_x, init_y,
            out_w, out_h, codec,
            include_audio=False,
        )
        print(f"  chunk {idx+1}/{len(chunks)}: frames [{f_start},{f_end}) "
              f"t=[{seek_t:.2f},{seek_t+duration_t:.2f}]  sendcmd lines~{n_written}")
        proc = subprocess.run(cmd)
        if proc.returncode != 0:
            print(f"chunk {idx} failed (code {proc.returncode}). Command:")
            print(" ".join(cmd))
            return proc.returncode

    # Concat chunks (video only) into a temp file, then mux source audio in one final pass.
    concat_list = f"{base}_concat.txt"
    with open(concat_list, "w", encoding="utf-8") as f:
        for _, _, _, chunk_out in chunks:
            # ffmpeg concat demuxer needs forward slashes and quoted file paths.
            p = chunk_out.replace("\\", "/")
            f.write(f"file '{p}'\n")

    temp_concat = f"{base}_concat_video.mp4"
    concat_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-f", "concat", "-safe", "0",
        "-i", concat_list,
        "-c", "copy",
        "-movflags", "+faststart",
        temp_concat,
    ]
    print(f"Concatenating {len(chunks)} chunk(s) -> {temp_concat}")
    proc = subprocess.run(concat_cmd)
    if proc.returncode != 0:
        print(f"Concat failed (code {proc.returncode}). Chunk files preserved.")
        return proc.returncode

    # Mux audio from the original. We only want the portion the rendered video actually covers.
    audio_duration = total_frames / max(fps, 0.001)
    mux_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-i", temp_concat,
        "-i", input_video,
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c", "copy",
        "-t", f"{audio_duration:.6f}",
        "-movflags", "+faststart",
        final_output_file,
    ]
    print(f"Muxing source audio -> {final_output_file}")
    proc = subprocess.run(mux_cmd)
    if proc.returncode != 0:
        print(f"Audio mux failed (code {proc.returncode}); the silent concat is at {temp_concat}")
        return proc.returncode

    # Cleanup chunk artifacts on success.
    for _, _, sendcmd_path, chunk_out in chunks:
        for p in (sendcmd_path, chunk_out):
            try:
                os.remove(p)
            except OSError:
                pass
    for p in (concat_list, temp_concat):
        try:
            os.remove(p)
        except OSError:
            pass

    elapsed = time.perf_counter() - t0
    fps_eff = total_frames / max(elapsed, 0.001)
    print(f"\nDirect FFmpeg render elapsed: {elapsed:.2f}s ({fps_eff:.2f} fps for {total_frames} frame(s))")
    print(f"Final file saved as: {final_output_file}")
    return 0


def open_output_writer(
    args: argparse.Namespace,
    input_video: str,
    final_output_file: str,
    temp_video_file: str,
    fps: float,
    output_size: Tuple[int, int],
) -> Tuple[Any, str]:
    use_ffmpeg = args.encoder == "ffmpeg" or (args.encoder == "auto" and ffmpeg_exists())
    if use_ffmpeg:
        writer_impl = FFmpegWriter(
            final_output_file,
            input_video,
            fps,
            output_size,
            use_gpu=args.gpu_encode,
            codec=args.video_codec,
            nvenc_preset=args.nvenc_preset,
            cq=args.cq,
            crf=args.crf,
        )
        writer_mode = "ffmpeg"
    else:
        writer_impl = CV2Writer(temp_video_file, fps, output_size)
        writer_mode = "cv2"
    out = AsyncWriter(writer_impl, args.queue_size) if args.async_write else writer_impl
    return out, writer_mode


def finish_output_writer(writer_mode: str, temp_video_file: str, input_video: str, final_output_file: str) -> int:
    if writer_mode == "ffmpeg":
        print(f"Success! Final file saved as: {final_output_file}")
        return 0

    print("Merging audio from source...")
    try:
        merge_audio_with_ffmpeg(temp_video_file, input_video, final_output_file)
        print(f"Success! Final file saved as: {final_output_file}")
        try:
            os.remove(temp_video_file)
        except OSError:
            pass
    except FileNotFoundError:
        print("Error: FFmpeg not found in PATH. Audio was not merged.")
        print(f"Your video is saved as {temp_video_file} (silent).")
    except Exception as exc:
        print(f"Error during audio merge: {exc}")
        print(f"Your video is saved as {temp_video_file} (silent).")
        return 1
    return 0


def write_analysis_csv(path: str, rows: list[dict[str, Any]]) -> None:
    fieldnames = [
        "frame", "time", "ball_detected", "ball_x", "ball_y", "ball_conf", "ball_source",
        "motion_valid", "motion_x", "motion_y",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def read_analysis_csv(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows


def _float_or_nan(value: Any) -> float:
    try:
        if value == "" or value is None:
            return float("nan")
        return float(value)
    except Exception:
        return float("nan")


def _boolish(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def gaussian_smooth(values: np.ndarray, sigma_frames: float) -> np.ndarray:
    if sigma_frames <= 0.5 or values.size < 3:
        return values.astype(np.float64, copy=True)
    radius = int(max(1, round(3.0 * sigma_frames)))
    xs = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (xs / sigma_frames) ** 2)
    kernel /= max(kernel.sum(), 1e-9)
    padded = np.pad(values.astype(np.float64), (radius, radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def fill_target_path(
    obs_x: np.ndarray,
    obs_y: np.ndarray,
    valid: np.ndarray,
    home_x: float,
    home_y: float,
    max_gap_frames: int,
) -> Tuple[np.ndarray, np.ndarray, list[str]]:
    n = len(obs_x)
    filled_x = np.full(n, float(home_x), dtype=np.float64)
    filled_y = np.full(n, float(home_y), dtype=np.float64)
    source = ["home"] * n
    valid_idx = np.flatnonzero(valid)
    if valid_idx.size == 0:
        return filled_x, filled_y, source

    for idx in valid_idx:
        filled_x[idx] = obs_x[idx]
        filled_y[idx] = obs_y[idx]
        source[idx] = "observed"

    first = int(valid_idx[0])
    last = int(valid_idx[-1])
    if first <= max_gap_frames:
        filled_x[:first] = obs_x[first]
        filled_y[:first] = obs_y[first]
        source[:first] = ["backfill"] * first
    if (n - 1 - last) <= max_gap_frames:
        filled_x[last + 1:] = obs_x[last]
        filled_y[last + 1:] = obs_y[last]
        source[last + 1:] = ["forwardfill"] * (n - 1 - last)

    for a, b in zip(valid_idx[:-1], valid_idx[1:]):
        a = int(a)
        b = int(b)
        gap = b - a - 1
        if gap <= 0:
            continue
        if gap <= max_gap_frames:
            for j in range(1, gap + 1):
                t = j / float(gap + 1)
                idx = a + j
                filled_x[idx] = (1.0 - t) * obs_x[a] + t * obs_x[b]
                filled_y[idx] = (1.0 - t) * obs_y[a] + t * obs_y[b]
                source[idx] = "interp"
        else:
            source[a + 1:b] = ["home-gap"] * gap
    return filled_x, filled_y, source


def plan_camera_path(
    rows: list[dict[str, Any]],
    fps: float,
    width: int,
    match_rect: dict[str, float],
    home_x: float,
    home_y: float,
    w_wide: float,
    w_zoom: float,
    output_aspect: float,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    n = len(rows)
    if n == 0:
        return []
    obs_x = np.full(n, np.nan, dtype=np.float64)
    obs_y = np.full(n, np.nan, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)
    motion_x = np.full(n, np.nan, dtype=np.float64)
    motion_y = np.full(n, np.nan, dtype=np.float64)
    motion_valid = np.zeros(n, dtype=bool)
    obs_source = ["none"] * n

    for i, row in enumerate(rows):
        if _boolish(row.get("ball_detected")):
            x = _float_or_nan(row.get("ball_x"))
            y = _float_or_nan(row.get("ball_y"))
            if np.isfinite(x) and np.isfinite(y):
                obs_x[i], obs_y[i] = clamp_point_to_rect(x, y, match_rect)
                valid[i] = True
                obs_source[i] = "ball"
        if _boolish(row.get("motion_valid")):
            x = _float_or_nan(row.get("motion_x"))
            y = _float_or_nan(row.get("motion_y"))
            if np.isfinite(x) and np.isfinite(y):
                motion_x[i], motion_y[i] = clamp_point_to_rect(x, y, match_rect)
                motion_valid[i] = True

    max_gap = max(0, int(round(float(args.gap_fill_sec) * fps)))
    target_x, target_y, fill_source = fill_target_path(obs_x, obs_y, valid, home_x, home_y, max_gap)
    for i in range(n):
        if fill_source[i] in {"home", "home-gap"} and motion_valid[i]:
            target_x[i] = motion_x[i]
            target_y[i] = motion_y[i]
            fill_source[i] = "motion"

    smooth_frames = max(0.0, float(args.smooth_sec) * fps / 2.0)
    smooth_x = gaussian_smooth(target_x, smooth_frames)
    smooth_y = gaussian_smooth(target_y, smooth_frames)

    lookahead = max(0, int(round(float(args.lookahead_sec) * fps)))
    lookahead_weight = float(np.clip(args.lookahead_weight, 0.0, 1.0))
    if lookahead > 0 and lookahead_weight > 0:
        future_idx = np.minimum(np.arange(n) + lookahead, n - 1)
        aim_x = (1.0 - lookahead_weight) * smooth_x + lookahead_weight * smooth_x[future_idx]
        aim_y = (1.0 - lookahead_weight) * smooth_y + lookahead_weight * smooth_y[future_idx]
    else:
        aim_x, aim_y = smooth_x, smooth_y

    target_w = np.empty(n, dtype=np.float64)
    for i in range(n):
        aim_x[i], aim_y[i] = clamp_point_to_rect(float(aim_x[i]), float(aim_y[i]), match_rect)
        dist_x = abs(float(aim_x[i]) - float(home_x))
        ratio = min(dist_x / max(width / 4.0, 1.0), 1.0)
        tw = w_wide - (ratio * (w_wide - w_zoom))
        aim_x[i], aim_y[i], target_w[i] = clamp_crop_to_match_rect(
            float(aim_x[i]), float(aim_y[i]), float(tw), match_rect, output_aspect
        )

    dt = 1.0 / max(fps, 0.001)
    cam_x = np.empty(n, dtype=np.float64)
    cam_y = np.empty(n, dtype=np.float64)
    cam_w = np.empty(n, dtype=np.float64)
    cam_x[0], cam_y[0], cam_w[0] = clamp_crop_to_match_rect(
        float(aim_x[0]), float(aim_y[0]), float(target_w[0]), match_rect, output_aspect
    )
    vx = vy = vw = 0.0

    max_speed = float(args.camera_max_speed_px_s)
    max_accel = float(args.camera_max_accel_px_s2)
    max_zoom_speed = float(args.zoom_max_speed_px_s)
    max_zoom_accel = float(args.zoom_max_accel_px_s2)
    center_ease = max(0.001, float(args.camera_ease_sec))
    zoom_ease = max(0.001, float(args.zoom_ease_sec))

    for i in range(1, n):
        desired_vx = (aim_x[i] - cam_x[i - 1]) / center_ease
        desired_vy = (aim_y[i] - cam_y[i - 1]) / center_ease
        if max_speed > 0:
            speed = math.hypot(desired_vx, desired_vy)
            if speed > max_speed:
                scale = max_speed / max(speed, 1e-9)
                desired_vx *= scale
                desired_vy *= scale
        if max_accel > 0:
            dvx = float(np.clip(desired_vx - vx, -max_accel * dt, max_accel * dt))
            dvy = float(np.clip(desired_vy - vy, -max_accel * dt, max_accel * dt))
            vx += dvx
            vy += dvy
        else:
            vx, vy = desired_vx, desired_vy

        desired_vw = (target_w[i] - cam_w[i - 1]) / zoom_ease
        if max_zoom_speed > 0:
            desired_vw = float(np.clip(desired_vw, -max_zoom_speed, max_zoom_speed))
        if max_zoom_accel > 0:
            vw += float(np.clip(desired_vw - vw, -max_zoom_accel * dt, max_zoom_accel * dt))
        else:
            vw = desired_vw

        cam_x[i] = cam_x[i - 1] + vx * dt
        cam_y[i] = cam_y[i - 1] + vy * dt
        cam_w[i] = cam_w[i - 1] + vw * dt
        cam_x[i], cam_y[i], cam_w[i] = clamp_crop_to_match_rect(
            float(cam_x[i]), float(cam_y[i]), float(cam_w[i]), match_rect, output_aspect
        )

    # Final low-pass on the planned camera path. The spring physics above leaves residual
    # sub-pixel oscillation when the target is noisy (typical with detection noise + the
    # 2-source-pixel quantization from --analyze-scale<1). A short Gaussian here flattens
    # that into a steady output while preserving real pans and zooms. Zoom is smoothed
    # extra-heavily because zoom shimmer survives the GPU rescale much more than pans do.
    cam_smooth_frames = max(0.0, float(args.camera_smooth_sec) * fps / 2.0)
    zoom_smooth_frames = max(cam_smooth_frames, float(args.zoom_smooth_sec) * fps / 2.0)
    if cam_smooth_frames > 0.5 and n >= 3:
        cam_x = gaussian_smooth(cam_x, cam_smooth_frames)
        cam_y = gaussian_smooth(cam_y, cam_smooth_frames)
    if zoom_smooth_frames > 0.5 and n >= 3:
        cam_w = gaussian_smooth(cam_w, zoom_smooth_frames)
    if (cam_smooth_frames > 0.5 or zoom_smooth_frames > 0.5) and n >= 3:
        for i in range(n):
            cam_x[i], cam_y[i], cam_w[i] = clamp_crop_to_match_rect(
                float(cam_x[i]), float(cam_y[i]), float(cam_w[i]), match_rect, output_aspect
            )

    planned: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        planned.append({
            "frame": int(row.get("frame", i)),
            "time": float(row.get("time", i / max(fps, 0.001))),
            "cam_x": float(cam_x[i]),
            "cam_y": float(cam_y[i]),
            "cam_w": float(cam_w[i]),
            "cam_h": float(cam_w[i] / output_aspect),
            "target_x": float(aim_x[i]),
            "target_y": float(aim_y[i]),
            "target_w": float(target_w[i]),
            "source": obs_source[i] if obs_source[i] != "none" else fill_source[i],
        })
    return planned


def write_camera_csv(path: str, rows: list[dict[str, Any]]) -> None:
    fieldnames = ["frame", "time", "cam_x", "cam_y", "cam_w", "cam_h", "target_x", "target_y", "target_w", "source"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def read_camera_csv(path: str) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append({
                "frame": int(float(row["frame"])),
                "cam_x": float(row["cam_x"]),
                "cam_y": float(row["cam_y"]),
                "cam_w": float(row["cam_w"]),
            })
    return rows


def run_analysis_pass(
    args: argparse.Namespace,
    reader: Any,
    model: YOLO,
    fps: float,
    render_frames: int,
    width: int,
    height: int,
    match_rect: dict[str, float],
    home_x: float,
    home_y: float,
    w_wide: float,
    ball_template: Optional[dict[str, Any]],
    use_half: bool,
) -> Tuple[list[dict[str, Any]], dict[str, int]]:
    del height
    last_ball_x, last_ball_y = float(home_x), float(home_y)
    frames_since_seen = int(RETURN_TIMEOUT * fps)
    timeout_frames = int(RETURN_TIMEOUT * fps)
    detection_attempts = 0
    roi_misses = 0
    full_scans = 0
    roi_scans = 0
    detections = 0
    prev_motion_gray: Optional[np.ndarray] = None
    rows: list[dict[str, Any]] = []
    frame_idx = 0

    while frame_idx < render_frames:
        ret, frame = reader.read()
        if not ret or frame is None:
            break

        motion_det = None
        motion_valid = False
        motion_x = motion_y = ""
        if args.motion_fallback:
            motion_det, prev_motion_gray = detect_motion_cluster(frame, prev_motion_gray, match_rect, args)
            if motion_det is not None:
                mx, my = clamp_point_to_rect(motion_det.x, motion_det.y, match_rect)
                motion_x, motion_y = f"{mx:.4f}", f"{my:.4f}"
                motion_valid = True

        ball_found = False
        ball_x = ball_y = ball_conf = ball_source = ""
        should_detect = (frame_idx % max(1, args.detect_every)) == 0
        if should_detect:
            use_full = should_use_fullscan(
                frame_idx, detection_attempts, frames_since_seen, timeout_frames, roi_misses, args
            )
            detection_attempts += 1
            if use_full:
                region, origin_x, origin_y = crop_rect_with_origin(frame, match_rect)
                source_name = "full"
                full_scans += 1
            else:
                region, origin_x, origin_y = choose_roi(
                    frame, last_ball_x, last_ball_y, w_wide, args, width, frame.shape[0], match_rect
                )
                source_name = "roi"
                roi_scans += 1

            det = detect_ball(
                model, region, origin_x, origin_y, width, args, use_half, source_name, ball_template, match_rect
            )
            if det is not None:
                ball_found = True
                last_ball_x, last_ball_y = clamp_point_to_rect(det.x, det.y, match_rect)
                frames_since_seen = 0
                roi_misses = 0
                detections += 1
                ball_x = f"{last_ball_x:.4f}"
                ball_y = f"{last_ball_y:.4f}"
                ball_conf = f"{det.conf:.5f}"
                ball_source = source_name
            else:
                if source_name == "roi":
                    roi_misses += 1
                else:
                    roi_misses = 0

            if args.profile_cuda_sync and torch is not None and has_cuda_device(args.device):
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass

        if not ball_found:
            frames_since_seen += 1

        rows.append({
            "frame": frame_idx,
            "time": f"{frame_idx / max(fps, 0.001):.6f}",
            "ball_detected": int(ball_found),
            "ball_x": ball_x,
            "ball_y": ball_y,
            "ball_conf": ball_conf,
            "ball_source": ball_source,
            "motion_valid": int(motion_valid),
            "motion_x": motion_x,
            "motion_y": motion_y,
        })
        frame_idx += 1
        if args.progress_every > 0 and frame_idx % args.progress_every == 0:
            progress = (frame_idx / render_frames) * 100 if render_frames < 10**12 else 0.0
            print(
                f"Analyzing: {progress:5.1f}% ({frame_idx}/{render_frames}) "
                f"det={detections}/{detection_attempts} full={full_scans} roi={roi_scans}",
                end="\r",
            )

    stats = {
        "frames": frame_idx,
        "detections": detections,
        "attempts": detection_attempts,
        "full_scans": full_scans,
        "roi_scans": roi_scans,
    }
    return rows, stats


def render_from_camera_csv(
    args: argparse.Namespace,
    input_video: str,
    final_output_file: str,
    temp_video_file: str,
    camera_csv: str,
    width: int,
    height: int,
    fps: float,
    render_frames: int,
) -> int:
    camera_rows = read_camera_csv(camera_csv)
    if not camera_rows:
        print(f"Camera CSV has no rows: {camera_csv}")
        return 1
    render_frames = min(render_frames, len(camera_rows))
    reader = open_frame_reader(args, input_video, width, height)
    out, writer_mode = open_output_writer(args, input_video, final_output_file, temp_video_file, fps, args.output_size)

    frame_idx = 0
    t0 = time.perf_counter()
    t_read = t_render = t_write = 0.0
    try:
        while frame_idx < render_frames:
            tick = time.perf_counter()
            ret, frame = reader.read()
            t_read += time.perf_counter() - tick
            if not ret or frame is None:
                break
            row = camera_rows[frame_idx]
            cam_x = row["cam_x"]
            cam_y = row["cam_y"]
            cam_w = row["cam_w"]

            render_start = time.perf_counter()
            crop_h = cam_w * args.output_size[1] / float(args.output_size[0])
            crop_img = get_seamless_crop(frame, cam_x, cam_y, cam_w, crop_h, width, height)
            if crop_img.shape[1] == args.output_size[0] and crop_img.shape[0] == args.output_size[1]:
                final_output = crop_img
            else:
                final_output = cv2.resize(crop_img, args.output_size, interpolation=cv2.INTER_LINEAR)
            t_render += time.perf_counter() - render_start

            write_start = time.perf_counter()
            out.write(final_output)
            t_write += time.perf_counter() - write_start

            frame_idx += 1
            if args.progress_every > 0 and frame_idx % args.progress_every == 0:
                elapsed = time.perf_counter() - t0
                progress = (frame_idx / render_frames) * 100 if render_frames else 0.0
                print(
                    f"Rendering planned path: {progress:5.1f}% ({frame_idx}/{render_frames}) "
                    f"{frame_idx / max(elapsed, 0.001):.2f} fps",
                    end="\r",
                )
    finally:
        reader.release()
        out.release()
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t0
    print(f"\nPlanned render elapsed: {elapsed:.2f}s ({frame_idx / max(elapsed, 0.001):.2f} fps)")
    print(f"Profile: read={t_read:.1f}s render_resize={t_render:.1f}s write_wait={t_write:.1f}s")
    return finish_output_writer(writer_mode, temp_video_file, input_video, final_output_file)


def _display_rect_to_frame_rect(
    rect: dict[str, float],
    scale: float,
    frame_w: int,
    frame_h: int,
    aspect: Optional[float] = None,
) -> dict[str, float]:
    mapped = {
        "x1": rect["x1"] / scale,
        "y1": rect["y1"] / scale,
        "x2": rect["x2"] / scale,
        "y2": rect["y2"] / scale,
    }
    mapped = normalize_rect(mapped, frame_w, frame_h)
    if aspect is None:
        return mapped

    cx, cy = rect_center(mapped)
    w = mapped["x2"] - mapped["x1"]
    h = mapped["y2"] - mapped["y1"]
    if w / max(h, 1.0) > aspect:
        w = h * aspect
    else:
        h = w / aspect
    fitted = {
        "x1": cx - w / 2.0,
        "y1": cy - h / 2.0,
        "x2": cx + w / 2.0,
        "y2": cy + h / 2.0,
    }
    return normalize_rect(fitted, frame_w, frame_h)


def _select_rect_interactive(
    display_frame: np.ndarray,
    scale: float,
    frame_w: int,
    frame_h: int,
    title: str,
    instruction: str,
    color: Tuple[int, int, int],
    aspect: Optional[float] = None,
    allow_skip: bool = False,
    overlay_rect: Optional[dict[str, float]] = None,
) -> Optional[dict[str, float]]:
    state: dict[str, Any] = {"dragging": False, "start": None, "end": None, "rect": None}

    def current_display_rect() -> Optional[dict[str, float]]:
        if state["rect"] is None:
            return None
        rect = state["rect"]
        return normalize_rect(rect, display_frame.shape[1], display_frame.shape[0])

    def mouse_callback(event: int, x: int, y: int, flags: int, param: Any) -> None:
        del flags, param
        if event == cv2.EVENT_LBUTTONDOWN:
            state["dragging"] = True
            state["start"] = (x, y)
            state["end"] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and state["dragging"]:
            state["end"] = (x, y)
            sx, sy = state["start"]
            state["rect"] = {"x1": sx, "y1": sy, "x2": x, "y2": y}
        elif event == cv2.EVENT_LBUTTONUP:
            state["dragging"] = False
            state["end"] = (x, y)
            sx, sy = state["start"]
            state["rect"] = {"x1": sx, "y1": sy, "x2": x, "y2": y}

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(title, mouse_callback)

    while True:
        canvas = display_frame.copy()
        if overlay_rect is not None:
            ox1 = int(round(overlay_rect["x1"] * scale))
            oy1 = int(round(overlay_rect["y1"] * scale))
            ox2 = int(round(overlay_rect["x2"] * scale))
            oy2 = int(round(overlay_rect["y2"] * scale))
            cv2.rectangle(canvas, (ox1, oy1), (ox2, oy2), (80, 180, 255), 2)

        rect = current_display_rect()
        if rect is not None:
            frame_rect = _display_rect_to_frame_rect(rect, scale, frame_w, frame_h, aspect)
            dx1 = int(round(frame_rect["x1"] * scale))
            dy1 = int(round(frame_rect["y1"] * scale))
            dx2 = int(round(frame_rect["x2"] * scale))
            dy2 = int(round(frame_rect["y2"] * scale))
            cv2.rectangle(canvas, (dx1, dy1), (dx2, dy2), color, 2)

        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 68), (0, 0, 0), -1)
        cv2.putText(canvas, instruction, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
        hint = "Drag rectangle. Enter/Space=accept  R=reset  Esc=cancel"
        if allow_skip:
            hint += "  S=skip"
        cv2.putText(canvas, hint, (14, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (220, 220, 220), 1)
        cv2.imshow(title, canvas)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 32):
            rect = current_display_rect()
            if rect is not None:
                return _display_rect_to_frame_rect(rect, scale, frame_w, frame_h, aspect)
        if allow_skip and key in (ord("s"), ord("S")):
            return None
        if key in (ord("r"), ord("R")):
            state["dragging"] = False
            state["start"] = None
            state["end"] = None
            state["rect"] = None
        if key == 27:
            raise KeyboardInterrupt("Setup cancelled")


def setup_camera_params(video_path: str) -> dict[str, Any]:
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        raise RuntimeError(f"Could not read first frame from {video_path}")

    display_h = 720
    ratio = display_h / frame.shape[0]
    display_w = int(frame.shape[1] * ratio)
    display_frame = cv2.resize(frame, (display_w, display_h))

    aspect = DEFAULT_OUTPUT_SIZE[0] / DEFAULT_OUTPUT_SIZE[1]
    try:
        match_rect = _select_rect_interactive(
            display_frame,
            ratio,
            frame.shape[1],
            frame.shape[0],
            "SETUP 1/3 - MATCH AREA",
            "Draw the 16:9 match rectangle. Camera and detections stay inside it.",
            (0, 255, 0),
            aspect=aspect,
            allow_skip=False,
        )
        zoom_rect = _select_rect_interactive(
            display_frame,
            ratio,
            frame.shape[1],
            frame.shape[0],
            "SETUP 2/3 - MAX ZOOM",
            "Draw the most zoomed-in 16:9 view (smaller = tighter on the ball). "
            "Press S to skip and use 60% of the match area.",
            (0, 200, 255),
            aspect=aspect,
            allow_skip=True,
            overlay_rect=match_rect,
        )
        ball_rect = _select_rect_interactive(
            display_frame,
            ratio,
            frame.shape[1],
            frame.shape[0],
            "SETUP 3/3 - BALL SAMPLE",
            "Draw a tight box around the ball for visual re-ranking. Press S to skip.",
            (0, 0, 255),
            aspect=None,
            allow_skip=True,
            overlay_rect=match_rect,
        )
    finally:
        cv2.destroyAllWindows()

    rect_w = match_rect["x2"] - match_rect["x1"]
    rect_h = match_rect["y2"] - match_rect["y1"]
    width_default = int(min(rect_w, rect_h * aspect))
    if zoom_rect is not None:
        zoom_w_raw = zoom_rect["x2"] - zoom_rect["x1"]
        width_zoom = int(max(320, min(width_default, zoom_w_raw)))
    else:
        width_zoom = max(640, int(width_default * 0.6))
    config: dict[str, Any] = {
        "input_width": int(frame.shape[1]),
        "input_height": int(frame.shape[0]),
        "match_rect": {**match_rect, "aspect": aspect},
        "home_rect": {**match_rect, "aspect": aspect},
        "width_default": max(640, width_default),
        "width_zoom": max(320, width_zoom),
    }
    if zoom_rect is not None:
        config["zoom_rect"] = {**zoom_rect, "aspect": aspect}
    if ball_rect is not None:
        sample = encode_ball_sample(frame, ball_rect)
        if sample is not None:
            config["ball_sample"] = sample
    return config


def camera_params_from_config(config: dict[str, Any]) -> dict[str, Any]:
    frame_w = int(config.get("input_width", 7680))
    frame_h = int(config.get("input_height", 3840))
    aspect = DEFAULT_OUTPUT_SIZE[0] / DEFAULT_OUTPUT_SIZE[1]

    rect_config = config.get("match_rect") or config.get("home_rect")
    if rect_config is not None:
        match_rect = normalize_rect(rect_config, frame_w, frame_h)
        cx, cy = rect_center(match_rect)
        rect_w = match_rect["x2"] - match_rect["x1"]
        rect_h = match_rect["y2"] - match_rect["y1"]
        width_default = int(config.get("width_default", min(rect_w, rect_h * aspect)))
        width_default = int(min(width_default, rect_w, rect_h * aspect))
        width_zoom = int(config.get("width_zoom", max(640, int(width_default * 0.6))))
        return {
            "center": (int(cx), int(cy)),
            "width_default": max(640, width_default),
            "width_zoom": max(640, min(width_default, width_zoom)),
            "match_rect": match_rect,
            "ball_template": decode_ball_template(config.get("ball_sample")),
        }

    if "center" in config:
        center = config["center"]
        match_rect = {"x1": 0.0, "y1": 0.0, "x2": float(frame_w), "y2": float(frame_h)}
        return {
            "center": (int(center[0]), int(center[1])),
            "width_default": int(config.get("width_default", 2560)),
            "width_zoom": int(config.get("width_zoom", 1280)),
            "match_rect": match_rect,
            "ball_template": decode_ball_template(config.get("ball_sample")),
        }

    if "home" in config:
        home = config["home"]
        center_x = int(((float(home["yaw"]) / 360.0) + 0.5) * frame_w)
        center_y = int((0.5 - (float(home["pitch"]) / 180.0)) * frame_h)
        width_default = int((float(home.get("hfov", 90.0)) / 360.0) * frame_w)
        match_rect = {"x1": 0.0, "y1": 0.0, "x2": float(frame_w), "y2": float(frame_h)}
        return {
            "center": (center_x, center_y),
            "width_default": max(640, width_default),
            "width_zoom": max(640, int(width_default * 0.6)),
            "match_rect": match_rect,
            "ball_template": decode_ball_template(config.get("ball_sample")),
        }

    raise ValueError("Unsupported setup config")


def load_camera_params(config_path: str) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    return camera_params_from_config(config)


def save_camera_config(config: dict[str, Any], config_path: str) -> None:
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def merge_audio_with_ffmpeg(temp_video: str, input_video: str, final_output: str) -> None:
    command = [
        "ffmpeg", "-y",
        "-i", temp_video,
        "-i", input_video,
        "-c", "copy",
        "-map", "0:v:0",
        "-map", "1:a:0?",
        "-shortest",
        final_output,
    ]
    subprocess.run(command, check=True)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    input_video = args.input_video

    if not os.path.exists(input_video):
        print(f"❌ Error: File '{input_video}' not found.")
        return 1

    if args.cv_threads > 0:
        cv2.setNumThreads(args.cv_threads)

    base_name, _ = os.path.splitext(input_video)
    final_output_file = args.output if args.output else f"{base_name}_final_audio.mp4"
    out_base, _ = os.path.splitext(final_output_file)
    temp_video_file = f"{out_base}_temp_video.mp4"

    print(f"🎬 Processing: {input_video}")

    # 1. Setup
    if args.setup:
        config_path = args.config or "ball_tracker_setup.json"
        try:
            setup_config = setup_camera_params(input_video)
        except KeyboardInterrupt:
            print("Setup cancelled.")
            return 1
        save_camera_config(setup_config, config_path)
        print(f"Saved setup to: {config_path}")
        return 0

    if args.config:
        print(f"Loading setup from: {args.config}")
        params = load_camera_params(args.config)
    else:
        setup_config = setup_camera_params(input_video)
        params = camera_params_from_config(setup_config)
    home_x, home_y = params["center"]
    w_wide = float(params["width_default"])
    w_zoom = float(params["width_zoom"])
    match_rect = params["match_rect"]
    ball_template = params.get("ball_template")

    # 2. Metadata + reader
    meta_cap = cv2.VideoCapture(input_video)
    if not meta_cap.isOpened():
        print(f"❌ Error: Could not open '{input_video}'")
        return 1
    try:
        meta_cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    except Exception:
        pass

    total_frames = int(meta_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = meta_cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    width = int(meta_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(meta_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    meta_cap.release()

    output_aspect = args.output_size[0] / args.output_size[1]
    match_rect = normalize_rect(match_rect, width, height)
    home_x, home_y = clamp_point_to_rect(float(home_x), float(home_y), match_rect)
    w_wide = min(w_wide, match_rect["x2"] - match_rect["x1"], (match_rect["y2"] - match_rect["y1"]) * output_aspect)
    w_zoom = min(w_zoom, w_wide)
    home_x, home_y, w_wide = clamp_crop_to_match_rect(home_x, home_y, w_wide, match_rect, output_aspect)
    w_zoom = min(w_zoom, w_wide)

    render_frames = total_frames if total_frames > 0 else 10**12
    if args.duration is not None:
        render_frames = min(render_frames, max(1, int(round(args.duration * fps))))

    if args.plan_from_analysis_csv:
        camera_csv = args.camera_csv or default_sidecar_path(final_output_file, "camera")
        rows = read_analysis_csv(args.plan_from_analysis_csv)
        planned = plan_camera_path(
            rows,
            fps,
            width,
            match_rect,
            home_x,
            home_y,
            w_wide,
            w_zoom,
            output_aspect,
            args,
        )
        write_camera_csv(camera_csv, planned)
        print(f"Camera path -> {camera_csv} ({len(planned)} frame(s))")
        return 0

    if args.render_from_camera_csv:
        if args.render_direct_ffmpeg:
            rc = render_direct_ffmpeg(
                args,
                input_video,
                final_output_file,
                args.render_from_camera_csv,
                fps,
                render_frames,
                match_rect,
            )
            if rc >= 0:
                return rc
            print("Direct-ffmpeg render unavailable; falling back to Python render path")
        return render_from_camera_csv(
            args,
            input_video,
            final_output_file,
            temp_video_file,
            args.render_from_camera_csv,
            width,
            height,
            fps,
            render_frames,
        )

    need_analysis = bool(args.analyze_only or args.two_pass)
    analysis_scale_req = max(0.05, min(1.0, float(args.analyze_scale))) if need_analysis else 1.0
    try:
        if need_analysis and analysis_scale_req < 0.999:
            reader, dec_w, dec_h, eff_scale = open_scaled_frame_reader(
                args, input_video, width, height, analysis_scale_req
            )
        else:
            reader = open_frame_reader(args, input_video, width, height)
            dec_w, dec_h, eff_scale = width, height, 1.0
    except Exception as exc:
        print(f"âŒ Error: Could not initialize reader '{args.reader}': {exc}")
        return 1
    # 3. Model
    print("🧠 Loading model...")
    print(f"Loading Model: {args.weights}")
    setup_torch_for_speed(args.device)
    use_half = bool(args.half and has_cuda_device(args.device) and not str(args.weights).lower().endswith(".engine"))
    model = YOLO(args.weights, task="detect")
    try:
        model.fuse()
    except Exception:
        pass

    # Warmup removes the first-call penalty from progress/FPS measurements.
    if args.warmup:
        try:
            warm_w = min(max(640, args.detect_width if args.detect_width > 0 else args.imgsz), width)
            warm_h = max(320, int(round(warm_w * height / max(width, 1))))
            dummy = np.zeros((warm_h, warm_w, 3), dtype=np.uint8)
            _ = model.predict(dummy, classes=[args.ball_class], conf=args.conf, device=args.device,
                              verbose=False, imgsz=args.imgsz, half=use_half, max_det=args.max_det)
            if torch is not None and has_cuda_device(args.device):
                torch.cuda.synchronize()
        except Exception as exc:
            print(f"⚠️  Detector warmup skipped: {exc}")

    if args.analyze_only or args.two_pass:
        analysis_csv = args.analysis_csv or default_sidecar_path(final_output_file, "analysis")
        camera_csv = args.camera_csv or default_sidecar_path(final_output_file, "camera")
        if eff_scale < 1.0:
            print(
                f"Analyze decode scale={eff_scale:.3f} -> {dec_w}x{dec_h} "
                f"(source {width}x{height}); ball coords are unscaled in the analysis CSV."
            )
        print(f"Analyzing timeline -> {analysis_csv}")
        t_analyze = time.perf_counter()

        if eff_scale < 1.0:
            # Run analysis in decode-space (smaller frames) and unscale coords afterwards
            # so the camera planner and renderer continue to operate in source pixels.
            scaled_match_rect = normalize_rect(
                {k: float(v) * eff_scale for k, v in match_rect.items()}, dec_w, dec_h
            )
            scaled_home_x = home_x * eff_scale
            scaled_home_y = home_y * eff_scale
            scaled_w_wide = w_wide * eff_scale
            analysis_args = copy.copy(args)
            analysis_args.roi_min_width = max(64, int(round(args.roi_min_width * eff_scale)))
            analysis_args.motion_width = max(64, int(round(args.motion_width * eff_scale)))
            rows, stats = run_analysis_pass(
                analysis_args, reader, model, fps, render_frames,
                dec_w, dec_h,
                scaled_match_rect, scaled_home_x, scaled_home_y, scaled_w_wide,
                ball_template, use_half,
            )
            unscale = 1.0 / eff_scale
            for row in rows:
                for key in ("ball_x", "ball_y", "motion_x", "motion_y"):
                    raw = row.get(key)
                    if raw in (None, ""):
                        continue
                    try:
                        row[key] = f"{float(raw) * unscale:.4f}"
                    except (TypeError, ValueError):
                        pass
        else:
            rows, stats = run_analysis_pass(
                args, reader, model, fps, render_frames,
                width, height, match_rect, home_x, home_y, w_wide,
                ball_template, use_half,
            )
        reader.release()
        write_analysis_csv(analysis_csv, rows)
        planned = plan_camera_path(
            rows,
            fps,
            width,
            match_rect,
            home_x,
            home_y,
            w_wide,
            w_zoom,
            output_aspect,
            args,
        )
        write_camera_csv(camera_csv, planned)
        elapsed_analyze = time.perf_counter() - t_analyze
        print(
            f"\nAnalysis complete: frames={stats['frames']} detections={stats['detections']}/{stats['attempts']} "
            f"full={stats['full_scans']} roi={stats['roi_scans']} elapsed={elapsed_analyze:.2f}s"
        )
        print(f"Camera path -> {camera_csv}")
        if args.analyze_only and not args.two_pass:
            return 0
        if args.render_direct_ffmpeg:
            rc = render_direct_ffmpeg(
                args,
                input_video,
                final_output_file,
                camera_csv,
                fps,
                min(render_frames, len(planned)),
                match_rect,
            )
            if rc >= 0:
                return rc
            print("Direct-ffmpeg render unavailable; falling back to Python render path")
        return render_from_camera_csv(
            args,
            input_video,
            final_output_file,
            temp_video_file,
            camera_csv,
            width,
            height,
            fps,
            min(render_frames, len(planned)),
        )

    # 4. Writer
    output_size = args.output_size
    use_ffmpeg = args.encoder == "ffmpeg" or (args.encoder == "auto" and ffmpeg_exists())
    if use_ffmpeg:
        writer_impl = FFmpegWriter(
            final_output_file,
            input_video,
            fps,
            output_size,
            use_gpu=args.gpu_encode,
            codec=args.video_codec,
            nvenc_preset=args.nvenc_preset,
            cq=args.cq,
            crf=args.crf,
        )
        writer_mode = "ffmpeg"
    else:
        writer_impl = CV2Writer(temp_video_file, fps, output_size)
        writer_mode = "cv2"

    out = AsyncWriter(writer_impl, args.queue_size) if args.async_write else writer_impl

    # 5. Physics state
    cam_x, cam_y = float(home_x), float(home_y)
    cam_w = w_wide
    vel_x = vel_y = vel_w = 0.0

    last_ball_x, last_ball_y = float(home_x), float(home_y)
    frames_since_seen = int(RETURN_TIMEOUT * fps)  # Start at home until ball is found.
    timeout_frames = int(RETURN_TIMEOUT * fps)
    detection_attempts = 0
    roi_misses = 0
    full_scans = 0
    roi_scans = 0
    detections = 0
    last_motion_x, last_motion_y = float(home_x), float(home_y)
    frames_since_motion = int(args.motion_hold_frames) + 1
    motion_fallbacks = 0
    prev_motion_gray: Optional[np.ndarray] = None

    print(f"Rendering {render_frames if render_frames < 10**12 else 'all'} frame(s)...")
    print(
        "Settings: "
        f"weights={args.weights} class={args.ball_class} imgsz={args.imgsz} detect_every={args.detect_every} "
        f"detect_width={args.detect_width} roi={args.roi_detect} output={output_size[0]}x{output_size[1]} "
        f"encoder={writer_mode} reader={args.reader} async_read={args.async_read} half={use_half} "
        f"match_rect=({match_rect['x1']:.0f},{match_rect['y1']:.0f})-({match_rect['x2']:.0f},{match_rect['y2']:.0f}) "
        f"ball_sample={ball_template is not None} motion_fallback={args.motion_fallback}"
    )

    frame_idx = 0
    t0 = time.perf_counter()
    t_read = t_detect = t_render = t_write = 0.0

    try:
        while frame_idx < render_frames:
            tick = time.perf_counter()
            ret, frame = reader.read()
            t_read += time.perf_counter() - tick
            if not ret or frame is None:
                break

            ball_found = False
            motion_det = None
            if args.motion_fallback:
                motion_det, prev_motion_gray = detect_motion_cluster(frame, prev_motion_gray, match_rect, args)
                if motion_det is not None:
                    last_motion_x, last_motion_y = clamp_point_to_rect(motion_det.x, motion_det.y, match_rect)
                    frames_since_motion = 0
                else:
                    frames_since_motion += 1
            should_detect = (frame_idx % max(1, args.detect_every)) == 0

            if should_detect:
                detect_start = time.perf_counter()
                use_full = should_use_fullscan(
                    frame_idx, detection_attempts, frames_since_seen, timeout_frames, roi_misses, args
                )
                detection_attempts += 1

                if use_full:
                    region, origin_x, origin_y = crop_rect_with_origin(frame, match_rect)
                    source_name = "full"
                    full_scans += 1
                else:
                    # Center ROI on the last known ball, not the current camera center. This helps if the spring lags.
                    region, origin_x, origin_y = choose_roi(
                        frame, last_ball_x, last_ball_y, cam_w, args, width, height, match_rect
                    )
                    source_name = "roi"
                    roi_scans += 1

                det = detect_ball(
                    model,
                    region,
                    origin_x,
                    origin_y,
                    width,
                    args,
                    use_half,
                    source_name,
                    ball_template,
                    match_rect,
                )
                if det is not None:
                    ball_found = True
                    last_ball_x, last_ball_y = clamp_point_to_rect(det.x, det.y, match_rect)
                    frames_since_seen = 0
                    roi_misses = 0
                    detections += 1
                else:
                    if source_name == "roi":
                        roi_misses += 1
                    else:
                        roi_misses = 0

                if args.profile_cuda_sync and torch is not None and has_cuda_device(args.device):
                    try:
                        torch.cuda.synchronize()
                    except Exception:
                        pass
                t_detect += time.perf_counter() - detect_start

            if not ball_found:
                frames_since_seen += 1

            # 6. Target logic
            target_x, target_y = float(home_x), float(home_y)
            target_w = w_wide
            target_source = "home"

            if frames_since_seen <= max(1, int(args.fallback_after_frames)):
                target_x, target_y = last_ball_x, last_ball_y
                target_source = "ball"
            elif args.motion_fallback and frames_since_motion <= max(1, int(args.motion_hold_frames)):
                target_x, target_y = last_motion_x, last_motion_y
                target_source = "motion"
                motion_fallbacks += 1
            elif frames_since_seen < timeout_frames:
                target_x, target_y = last_ball_x, last_ball_y
                target_source = "ball-coast"

            if target_source != "home":
                # Zoom logic
                dist_x = abs(target_x - home_x)
                max_dist = width / 4
                ratio = min(dist_x / max_dist, 1.0)
                target_w = w_wide - (ratio * (w_wide - w_zoom))
            target_x, target_y = clamp_point_to_rect(target_x, target_y, match_rect)
            target_x, target_y, target_w = clamp_crop_to_match_rect(
                target_x, target_y, target_w, match_rect, output_aspect
            )

            # 7. Physics
            delta_x = target_x - cam_x
            delta_y = target_y - cam_y
            vel_x = (vel_x + (delta_x * SPRING_TENSION)) * SPRING_FRICTION
            vel_y = (vel_y + (delta_y * SPRING_TENSION)) * SPRING_FRICTION
            cam_x += vel_x
            cam_y += vel_y

            delta_w = target_w - cam_w
            vel_w = (vel_w + (delta_w * ZOOM_TENSION)) * ZOOM_FRICTION
            cam_w += vel_w
            cam_x, cam_y, cam_w = clamp_crop_to_match_rect(cam_x, cam_y, cam_w, match_rect, output_aspect)

            # 8. Render
            render_start = time.perf_counter()
            crop_h = cam_w * 9.0 / 16.0
            crop_img = get_seamless_crop(frame, cam_x, cam_y, cam_w, crop_h, width, height)
            if crop_img.shape[1] == output_size[0] and crop_img.shape[0] == output_size[1]:
                final_output = crop_img
            else:
                final_output = cv2.resize(crop_img, output_size, interpolation=cv2.INTER_LINEAR)
            t_render += time.perf_counter() - render_start

            write_start = time.perf_counter()
            out.write(final_output)
            t_write += time.perf_counter() - write_start

            frame_idx += 1
            if args.progress_every > 0 and frame_idx % args.progress_every == 0:
                elapsed = time.perf_counter() - t0
                progress = (frame_idx / render_frames) * 100 if render_frames < 10**12 else 0.0
                print(
                    f"Rendering: {progress:5.1f}% ({frame_idx}/{render_frames}) "
                    f"{frame_idx / max(elapsed, 0.001):.2f} fps | "
                    f"det={detections}/{detection_attempts} full={full_scans} roi={roi_scans} motion={motion_fallbacks}",
                    end="\r",
                )

    finally:
        reader.release()
        out.release()
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t0
    print(f"\nRender elapsed: {elapsed:.2f}s ({frame_idx / max(elapsed, 0.001):.2f} fps)")
    print(
        "Profile: "
        f"read={t_read:.1f}s detect={t_detect:.1f}s render_resize={t_render:.1f}s write_wait={t_write:.1f}s | "
        f"detections={detections}, attempts={detection_attempts}, full_scans={full_scans}, "
        f"roi_scans={roi_scans}, motion_fallback_frames={motion_fallbacks}"
    )
    print("✅ Video rendering complete.")

    # 9. Audio merge for cv2 mode only. FFmpeg mode muxes audio while writing video.
    if writer_mode == "ffmpeg":
        print(f"🎉 Success! Final file saved as: {final_output_file}")
        return 0

    print("🔊 Merging audio from source...")
    try:
        merge_audio_with_ffmpeg(temp_video_file, input_video, final_output_file)
        print(f"🎉 Success! Final file saved as: {final_output_file}")
        try:
            os.remove(temp_video_file)
        except OSError:
            pass
    except FileNotFoundError:
        print("❌ Error: FFmpeg not found in PATH. Audio was not merged.")
        print(f"Your video is saved as {temp_video_file} (silent).")
    except Exception as exc:
        print(f"❌ Error during audio merge: {exc}")
        print(f"Your video is saved as {temp_video_file} (silent).")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
