#!/usr/bin/env python3
"""
Pre-label soccer-ball frames for YOLO fine-tuning.

This builds a YOLO dataset from a folder of extracted frames:
- images/train, images/val
- labels/train, labels/val
- data.yaml
- review/review.csv plus optional preview JPGs

The labels are only a starting point. Open the result in a label tool, fix misses
and false positives, then train.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import shutil
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

try:
    import torch
except Exception:
    torch = None


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Auto-prelabel ball frames into a YOLO dataset")
    parser.add_argument("--frames", default="datasets/ball_0508/raw_frames", help="Folder of extracted frames")
    parser.add_argument("--out", default="datasets/ball_0508", help="Dataset output root")
    parser.add_argument("--weights", default="soccer_ball.pt", help="Detector weights used for pre-labeling")
    parser.add_argument("--class-id", type=int, default=0, help="Ball class id in the detector weights")
    parser.add_argument("--conf", type=float, default=0.10, help="Low confidence threshold for pre-labeling")
    parser.add_argument("--review-conf", type=float, default=0.35, help="Detections below this are marked for review")
    parser.add_argument("--imgsz", type=int, default=1280, help="YOLO inference image size")
    parser.add_argument("--device", default="0", help="YOLO device, e.g. 0, cuda:0, or cpu")
    parser.add_argument("--max-det", type=int, default=5, help="Max detector boxes per frame before selecting best")
    parser.add_argument("--val-frac", type=float, default=0.15, help="Validation split fraction")
    parser.add_argument("--seed", type=int, default=7, help="Deterministic split seed")
    parser.add_argument("--limit", type=int, default=None, help="Only process first N frames, for smoke tests")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing images/labels/review outputs")
    parser.add_argument("--copy-mode", choices=["hardlink", "copy"], default="hardlink",
                        help="hardlink saves disk space when frames and dataset are on the same drive")
    parser.add_argument("--preview", choices=["none", "review", "all"], default="review",
                        help="Write preview JPGs: none, only low_conf/empty, or all frames")
    parser.add_argument("--preview-width", type=int, default=1280, help="Preview image width")
    parser.add_argument("--half", action="store_true", help="Use FP16 on CUDA for .pt weights")
    return parser


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def reset_outputs(out_root: Path, overwrite: bool) -> None:
    targets = [out_root / "images", out_root / "labels", out_root / "review"]
    existing = [p for p in targets if p.exists()]
    if existing and not overwrite:
        names = ", ".join(str(p) for p in existing)
        raise RuntimeError(f"Output folders already exist ({names}). Use --overwrite to rebuild them.")
    for p in existing:
        shutil.rmtree(p)


def ensure_dirs(out_root: Path) -> None:
    for rel in [
        "images/train",
        "images/val",
        "labels/train",
        "labels/val",
        "review/previews",
    ]:
        (out_root / rel).mkdir(parents=True, exist_ok=True)


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    if dst.exists():
        dst.unlink()
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def can_use_half(device: str, weights: Path, requested: bool) -> bool:
    if not requested or weights.suffix.lower() == ".engine":
        return False
    if torch is None or not torch.cuda.is_available():
        return False
    return str(device).lower() not in {"cpu", "mps"}


def make_split(paths: list[Path], val_frac: float, seed: int) -> dict[Path, str]:
    shuffled = paths[:]
    random.Random(seed).shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * max(0.0, min(0.5, val_frac)))))
    val_set = set(shuffled[:n_val])
    return {p: ("val" if p in val_set else "train") for p in paths}


def write_data_yaml(out_root: Path) -> None:
    root = out_root.resolve().as_posix()
    text = f"""path: {root}
train: images/train
val: images/val

names:
  0: ball
"""
    (out_root / "data.yaml").write_text(text, encoding="utf-8")
    (out_root / "classes.txt").write_text("ball\n", encoding="utf-8")


def best_box(result) -> tuple[Optional[np.ndarray], float]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return None, 0.0
    confs = boxes.conf.detach().cpu().numpy()
    idx = int(np.argmax(confs))
    xywhn = boxes.xywhn[idx].detach().cpu().numpy().astype(float)
    conf = float(confs[idx])
    return xywhn, conf


def draw_preview(src: Path, dst: Path, xywhn: Optional[np.ndarray], conf: float, status: str, width: int) -> None:
    img = cv2.imread(str(src))
    if img is None:
        return
    h, w = img.shape[:2]
    if xywhn is not None:
        cx, cy, bw, bh = xywhn.tolist()
        x1 = int((cx - bw / 2.0) * w)
        y1 = int((cy - bh / 2.0) * h)
        x2 = int((cx + bw / 2.0) * w)
        y2 = int((cy + bh / 2.0) * h)
        color = (0, 255, 0) if status == "detected" else (0, 255, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, f"ball {conf:.2f}", (max(0, x1), max(24, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    else:
        cv2.putText(img, "EMPTY - check if ball is visible", (20, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)

    if width > 0 and img.shape[1] > width:
        scale = width / float(img.shape[1])
        img = cv2.resize(img, (width, int(round(img.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 90])


def should_preview(mode: str, status: str) -> bool:
    if mode == "all":
        return True
    if mode == "review":
        return status in {"empty", "low_conf"}
    return False


def main() -> int:
    args = build_parser().parse_args()
    frames_dir = Path(args.frames)
    out_root = Path(args.out)
    weights = Path(args.weights)

    if not frames_dir.exists():
        raise FileNotFoundError(f"Frames folder not found: {frames_dir}")
    if not weights.exists() and weights.suffix:
        raise FileNotFoundError(f"Weights not found: {weights}")

    paths = list_images(frames_dir)
    if args.limit is not None:
        paths = paths[: max(0, args.limit)]
    if not paths:
        raise RuntimeError(f"No images found in {frames_dir}")

    reset_outputs(out_root, args.overwrite)
    ensure_dirs(out_root)
    write_data_yaml(out_root)
    split_for = make_split(paths, args.val_frac, args.seed)

    model = YOLO(str(weights), task="detect")
    use_half = can_use_half(args.device, weights, args.half)

    review_csv = out_root / "review" / "review.csv"
    counts = {"detected": 0, "low_conf": 0, "empty": 0}

    with review_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image", "split", "label", "status", "conf", "x", "y", "w", "h", "preview"],
        )
        writer.writeheader()

        for src in tqdm(paths, total=len(paths), desc="Pre-labeling", unit="img"):
            result = model.predict(
                source=str(src),
                classes=[args.class_id],
                conf=args.conf,
                imgsz=args.imgsz,
                device=args.device,
                half=use_half,
                max_det=args.max_det,
                verbose=False,
            )[0]
            split = split_for[src]
            img_dst = out_root / "images" / split / src.name
            label_dst = out_root / "labels" / split / f"{src.stem}.txt"
            link_or_copy(src, img_dst, args.copy_mode)

            xywhn, conf = best_box(result)
            if xywhn is None:
                status = "empty"
                label_dst.write_text("", encoding="utf-8")
                row_xy = ["", "", "", ""]
            else:
                status = "detected" if conf >= args.review_conf else "low_conf"
                label_dst.write_text(
                    "0 " + " ".join(f"{float(v):.8f}" for v in xywhn.tolist()) + "\n",
                    encoding="utf-8",
                )
                row_xy = [f"{float(v):.8f}" for v in xywhn.tolist()]

            counts[status] += 1
            preview_rel = ""
            if should_preview(args.preview, status):
                preview_dst = out_root / "review" / "previews" / f"{src.stem}_{status}.jpg"
                draw_preview(src, preview_dst, xywhn, conf, status, args.preview_width)
                preview_rel = preview_dst.relative_to(out_root).as_posix()

            writer.writerow({
                "image": img_dst.relative_to(out_root).as_posix(),
                "split": split,
                "label": label_dst.relative_to(out_root).as_posix(),
                "status": status,
                "conf": f"{conf:.5f}" if xywhn is not None else "",
                "x": row_xy[0],
                "y": row_xy[1],
                "w": row_xy[2],
                "h": row_xy[3],
                "preview": preview_rel,
            })

    print(f"Dataset: {out_root.resolve()}")
    print(f"Frames: {len(paths)}")
    print(f"Detected: {counts['detected']}")
    print(f"Low confidence review: {counts['low_conf']}")
    print(f"Empty/missed review: {counts['empty']}")
    print(f"Review CSV: {review_csv}")
    print(f"Data YAML: {out_root / 'data.yaml'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
