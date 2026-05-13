#!/usr/bin/env python3
"""
Minimal local YOLO label reviewer for one-class ball labels.

Controls:
- Left-drag: create/replace the ball box
- D: delete label / mark empty
- Space or Enter: save and next
- B: back
- S: skip without saving
- Q or Esc: quit
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Review/fix one-class YOLO ball labels")
    parser.add_argument("--dataset", default="datasets/ball_0508", help="YOLO dataset root")
    parser.add_argument("--review-csv", default=None, help="Optional review.csv path")
    parser.add_argument("--statuses", default="empty,low_conf",
                        help="Comma statuses from review.csv to review, or 'all'")
    parser.add_argument("--split", choices=["train", "val", "all"], default="all",
                        help="Split to review when not using review.csv")
    parser.add_argument("--start", type=int, default=0, help="Start index")
    parser.add_argument("--display-width", type=int, default=1700, help="Max display width")
    return parser


def yolo_to_xyxy(values: list[float], w: int, h: int) -> tuple[int, int, int, int]:
    cx, cy, bw, bh = values
    x1 = int(round((cx - bw / 2.0) * w))
    y1 = int(round((cy - bh / 2.0) * h))
    x2 = int(round((cx + bw / 2.0) * w))
    y2 = int(round((cy + bh / 2.0) * h))
    return x1, y1, x2, y2


def xyxy_to_yolo(box: tuple[int, int, int, int], w: int, h: int) -> list[float]:
    x1, y1, x2, y2 = box
    x1, x2 = sorted((max(0, min(w - 1, x1)), max(0, min(w - 1, x2))))
    y1, y2 = sorted((max(0, min(h - 1, y1)), max(0, min(h - 1, y2))))
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0
    return [cx / w, cy / h, bw / w, bh / h]


def load_label(label_path: Path, w: int, h: int) -> Optional[tuple[int, int, int, int]]:
    if not label_path.exists() or label_path.stat().st_size == 0:
        return None
    line = label_path.read_text(encoding="utf-8").strip().splitlines()[0]
    parts = line.split()
    if len(parts) < 5:
        return None
    vals = [float(v) for v in parts[1:5]]
    return yolo_to_xyxy(vals, w, h)


def save_label(label_path: Path, box: Optional[tuple[int, int, int, int]], w: int, h: int) -> None:
    label_path.parent.mkdir(parents=True, exist_ok=True)
    if box is None:
        label_path.write_text("", encoding="utf-8")
        return
    vals = xyxy_to_yolo(box, w, h)
    label_path.write_text("0 " + " ".join(f"{v:.8f}" for v in vals) + "\n", encoding="utf-8")


def infer_label_path(dataset: Path, image_path: Path) -> Path:
    parts = image_path.parts
    if "images" not in parts:
        raise ValueError(f"Image is not under an images split: {image_path}")
    split = parts[parts.index("images") + 1]
    return dataset / "labels" / split / f"{image_path.stem}.txt"


def load_review_items(dataset: Path, review_csv: Path, statuses: str) -> list[tuple[Path, Path, str]]:
    wanted = None if statuses.lower() == "all" else {s.strip() for s in statuses.split(",") if s.strip()}
    items = []
    with review_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            status = row.get("status", "")
            if wanted is not None and status not in wanted:
                continue
            img = dataset / row["image"]
            label = dataset / row["label"]
            items.append((img, label, status))
    return items


def load_split_items(dataset: Path, split: str) -> list[tuple[Path, Path, str]]:
    splits = ["train", "val"] if split == "all" else [split]
    items = []
    for sp in splits:
        img_dir = dataset / "images" / sp
        for img in sorted(img_dir.glob("*")):
            if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            items.append((img, infer_label_path(dataset, img), sp))
    return items


def fit_image(img: np.ndarray, max_width: int) -> tuple[np.ndarray, float]:
    if max_width <= 0 or img.shape[1] <= max_width:
        return img.copy(), 1.0
    scale = max_width / float(img.shape[1])
    out = cv2.resize(img, (max_width, int(round(img.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    return out, scale


def main() -> int:
    args = build_parser().parse_args()
    dataset = Path(args.dataset)
    review_csv = Path(args.review_csv) if args.review_csv else dataset / "review" / "review.csv"
    if review_csv.exists():
        items = load_review_items(dataset, review_csv, args.statuses)
    else:
        items = load_split_items(dataset, args.split)
    if not items:
        print("No images to review.")
        return 0

    state = {"dragging": False, "start": None, "box": None, "dirty": False}
    window = "Ball label review"

    def on_mouse(event: int, x: int, y: int, flags: int, param: dict) -> None:
        del flags
        scale = param["scale"]
        if event == cv2.EVENT_LBUTTONDOWN:
            state["dragging"] = True
            state["start"] = (int(x / scale), int(y / scale))
        elif event == cv2.EVENT_MOUSEMOVE and state["dragging"]:
            sx, sy = state["start"]
            state["box"] = (sx, sy, int(x / scale), int(y / scale))
            state["dirty"] = True
        elif event == cv2.EVENT_LBUTTONUP:
            sx, sy = state["start"]
            state["box"] = (sx, sy, int(x / scale), int(y / scale))
            state["dragging"] = False
            state["dirty"] = True

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    idx = max(0, min(args.start, len(items) - 1))
    while 0 <= idx < len(items):
        img_path, label_path, status = items[idx]
        img = cv2.imread(str(img_path))
        if img is None:
            idx += 1
            continue
        h, w = img.shape[:2]
        state["box"] = load_label(label_path, w, h)
        state["dirty"] = False

        while True:
            canvas, scale = fit_image(img, args.display_width)
            if state["box"] is not None:
                x1, y1, x2, y2 = state["box"]
                p1 = (int(x1 * scale), int(y1 * scale))
                p2 = (int(x2 * scale), int(y2 * scale))
                cv2.rectangle(canvas, p1, p2, (0, 255, 0), 2)
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 72), (0, 0, 0), -1)
            title = f"{idx + 1}/{len(items)}  {status}  {img_path.name}"
            cv2.putText(canvas, title, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
            cv2.putText(canvas, "Drag=set box  D=empty  Space/Enter=save next  B=back  S=skip  Q/Esc=quit",
                        (14, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (220, 220, 220), 1)
            cv2.setMouseCallback(window, on_mouse, {"scale": scale})
            cv2.imshow(window, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):
                cv2.destroyAllWindows()
                return 0
            if key in (ord("d"), ord("D")):
                state["box"] = None
                state["dirty"] = True
            if key in (ord("s"), ord("S")):
                idx += 1
                break
            if key in (ord("b"), ord("B")):
                idx = max(0, idx - 1)
                break
            if key in (13, 32):
                save_label(label_path, state["box"], w, h)
                idx += 1
                break

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
