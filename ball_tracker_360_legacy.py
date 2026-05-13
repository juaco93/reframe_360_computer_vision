import cv2
import numpy as np
import time
import argparse
import os
import sys
import subprocess
import json
import shutil
from ultralytics import YOLO

# --- CONFIGURATION ---
MODEL_FILE = 'yolo11m.pt'
OUTPUT_SIZE = (3840, 2160) 

# Physics Tuning
SPRING_TENSION = 0.015  
SPRING_FRICTION = 0.85  
ZOOM_TENSION = 0.02
ZOOM_FRICTION = 0.85
RETURN_TIMEOUT = 5.0    

# --- ARGUMENTS ---
parser = argparse.ArgumentParser()
parser.add_argument("input_video", help="Path to input video")
parser.add_argument("--output", default=None, help="Output video path")
parser.add_argument("--duration", type=float, default=None, help="Only render the first N seconds")
parser.add_argument("--config", default=None, help="Optional setup JSON with home_rect/home view")
parser.add_argument("--weights", default=MODEL_FILE, help="YOLO weights")
parser.add_argument("--ball-class", type=int, default=32, help="Ball class id: 32 for COCO, 0 for soccer_ball.pt")
parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
parser.add_argument("--imgsz", type=int, default=1280, help="YOLO inference size")
parser.add_argument("--device", default="0", help="YOLO device, e.g. 0, cuda:0, or cpu")
parser.add_argument("--detect-every", type=int, default=1, help="Run YOLO every N frames and coast between detections")
parser.add_argument("--encoder", choices=["cv2", "ffmpeg"], default="cv2", help="Video encoder")
parser.add_argument("--gpu-encode", action="store_true", help="Use NVENC when --encoder ffmpeg")
parser.add_argument("--video-codec", default=None, help="ffmpeg video codec override")
parser.add_argument("--cq", type=int, default=23, help="NVENC quality, lower is better")
parser.add_argument("--crf", type=int, default=23, help="libx264 quality, lower is better")
args = parser.parse_args()
INPUT_VIDEO = args.input_video

if not os.path.exists(INPUT_VIDEO):
    print(f"❌ Error: File '{INPUT_VIDEO}' not found.")
    sys.exit(1)

base_name, ext = os.path.splitext(INPUT_VIDEO)
FINAL_OUTPUT_FILE = args.output if args.output else f"{base_name}_final_audio.mp4" # Final result
out_base, _ = os.path.splitext(FINAL_OUTPUT_FILE)
TEMP_VIDEO_FILE = f"{out_base}_temp_video.mp4" # Video only (no audio)

# --- HELPER FUNCTIONS ---
def get_seamless_crop(frame, center_x, center_y, c_w, c_h, img_w, img_h):
    c_w, c_h = int(c_w), int(c_h)
    c_w = max(10, min(img_w, c_w)) # Safety Clamp
    c_h = max(10, min(img_h, c_h))

    x = int(center_x - c_w / 2)
    y = int(center_y - c_h / 2)
    y = max(0, min(y, img_h - c_h)) 

    if x < 0:
        overlap = abs(x)
        part1 = frame[y:y+c_h, img_w-overlap:img_w]
        part2 = frame[y:y+c_h, 0:c_w-overlap]
        crop = np.hstack((part1, part2))
    elif x + c_w > img_w:
        overlap = (x + c_w) - img_w
        part1 = frame[y:y+c_h, x:img_w]
        part2 = frame[y:y+c_h, 0:overlap]
        crop = np.hstack((part1, part2))
    else:
        crop = frame[y:y+c_h, x:x+c_w]
    return crop

def get_shortest_delta(current, target, total_width):
    delta = target - current
    if delta > total_width / 2: delta -= total_width
    elif delta < -total_width / 2: delta += total_width
    return delta

class FFmpegWriter:
    def __init__(self, output_path, input_path, fps, output_size, use_gpu=False,
                 codec=None, cq=23, crf=23):
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg not found in PATH")
        out_w, out_h = output_size
        if codec is None:
            codec = "h264_nvenc" if use_gpu else "libx264"

        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{out_w}x{out_h}", "-pix_fmt", "bgr24", "-r", str(fps),
            "-i", "-",
            "-i", input_path,
            "-map", "0:v:0", "-map", "1:a:0?",
        ]
        if codec in ("h264_nvenc", "hevc_nvenc"):
            cmd += ["-c:v", codec, "-preset", "p5", "-rc", "vbr", "-cq", str(cq)]
        elif codec == "libx264":
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf)]
        else:
            cmd += ["-c:v", codec]
        cmd += ["-pix_fmt", "yuv420p", "-c:a", "copy", "-shortest", "-movflags", "+faststart", output_path]

        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame):
        try:
            self.proc.stdin.write(frame.tobytes())
        except BrokenPipeError as e:
            raise RuntimeError("ffmpeg writer closed unexpectedly") from e

    def release(self):
        if self.proc.stdin:
            self.proc.stdin.close()
        rc = self.proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with code {rc}")

def setup_camera_params(video_path):
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    
    display_h = 720
    ratio = display_h / frame.shape[0]
    display_w = int(frame.shape[1] * ratio)
    display_frame = cv2.resize(frame, (display_w, display_h))
    
    params = {
        'center': (int(frame.shape[1]/2), int(frame.shape[0]/2)),
        'width_default': 2560,
        'width_zoom': 1280
    }

    def mouse_callback(event, x, y, flags, param):
        step = 100
        if param['phase'] == 1:
            if event == cv2.EVENT_LBUTTONDOWN:
                params['center'] = (int(x / ratio), int(y / ratio))
            elif event == cv2.EVENT_MOUSEWHEEL:
                if flags > 0: params['width_default'] = max(640, params['width_default'] - step)
                else: params['width_default'] = min(frame.shape[1], params['width_default'] + step)
        elif param['phase'] == 2:
            if event == cv2.EVENT_MOUSEWHEEL:
                if flags > 0: params['width_zoom'] = max(640, params['width_zoom'] - step)
                else: params['width_zoom'] = min(params['width_default'], params['width_zoom'] + step)

    window_name = "SETUP WIZARD"
    cv2.namedWindow(window_name)
    
    # Phase 1
    cv2.setMouseCallback(window_name, mouse_callback, {'phase': 1})
    while True:
        temp = display_frame.copy()
        cx, cy = int(params['center'][0]*ratio), int(params['center'][1]*ratio)
        w, h = int(params['width_default']*ratio), int((params['width_default']*9/16)*ratio)
        cv2.rectangle(temp, (cx-w//2, cy-h//2), (cx+w//2, cy+h//2), (0, 255, 0), 2)
        cv2.putText(temp, "STEP 1: Set HOME & WIDE FOV (Space)", (20, 40), 1, 1.5, (0, 255, 0), 2)
        cv2.imshow(window_name, temp)
        if cv2.waitKey(1) == 32: break

    # Phase 2
    cv2.setMouseCallback(window_name, mouse_callback, {'phase': 2})
    params['width_zoom'] = int(params['width_default'] * 0.6) 
    while True:
        temp = display_frame.copy()
        cx, cy = int(params['center'][0]*ratio), int(params['center'][1]*ratio)
        w, h = int(params['width_zoom']*ratio), int((params['width_zoom']*9/16)*ratio)
        cv2.rectangle(temp, (cx-w//2, cy-h//2), (cx+w//2, cy+h//2), (0, 0, 255), 3)
        cv2.putText(temp, "STEP 2: Set MAX ZOOM (Space)", (20, 40), 1, 1.5, (0, 0, 255), 2)
        cv2.imshow(window_name, temp)
        if cv2.waitKey(1) == 32: break

    cv2.destroyAllWindows()
    return params

def load_camera_params(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    if "home_rect" in config:
        rect = config["home_rect"]
        x1, y1 = float(rect["x1"]), float(rect["y1"])
        x2, y2 = float(rect["x2"]), float(rect["y2"])
        width_default = max(640, int(abs(x2 - x1)))
        return {
            "center": (int((x1 + x2) / 2), int((y1 + y2) / 2)),
            "width_default": width_default,
            "width_zoom": max(640, int(width_default * 0.6)),
        }

    if "center" in config:
        center = config["center"]
        return {
            "center": (int(center[0]), int(center[1])),
            "width_default": int(config.get("width_default", 2560)),
            "width_zoom": int(config.get("width_zoom", 1280)),
        }

    if "home" in config:
        frame_w = int(config.get("input_width", 7680))
        frame_h = int(config.get("input_height", 3840))
        home = config["home"]
        center_x = int(((float(home["yaw"]) / 360.0) + 0.5) * frame_w)
        center_y = int((0.5 - (float(home["pitch"]) / 180.0)) * frame_h)
        width_default = int((float(home.get("hfov", 90.0)) / 360.0) * frame_w)
        return {
            "center": (center_x, center_y),
            "width_default": max(640, width_default),
            "width_zoom": max(640, int(width_default * 0.6)),
        }

    raise ValueError(f"Unsupported setup config: {config_path}")

# --- MAIN LOGIC ---
if __name__ == "__main__":
    print(f"🎬 Processing: {INPUT_VIDEO}")

    # 1. Setup
    if args.config:
        print(f"Loading setup from: {args.config}")
        params = load_camera_params(args.config)
    else:
        params = setup_camera_params(INPUT_VIDEO)
    home_x, home_y = params['center']
    w_wide = float(params['width_default'])
    w_zoom = float(params['width_zoom'])

    # 2. Init Standard Reader (NO Threading, for exact Frame Sync)
    cap = cv2.VideoCapture(INPUT_VIDEO)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    render_frames = total_frames
    if args.duration is not None:
        render_frames = min(total_frames, max(1, int(round(args.duration * fps))))
    
    print(f"🧠 Loading Model...")
    print(f"Loading Model: {args.weights}")
    model = YOLO(args.weights, task='detect')
    
    # Init Writer
    if args.encoder == "ffmpeg":
        out = FFmpegWriter(
            FINAL_OUTPUT_FILE, INPUT_VIDEO, fps, OUTPUT_SIZE,
            use_gpu=args.gpu_encode, codec=args.video_codec, cq=args.cq, crf=args.crf,
        )
    else:
        out = cv2.VideoWriter(TEMP_VIDEO_FILE, cv2.VideoWriter_fourcc(*'mp4v'), fps, OUTPUT_SIZE)

    # Physics State
    cam_x, cam_y = float(home_x), float(home_y)
    cam_w = w_wide
    vel_x, vel_y, vel_w = 0.0, 0.0, 0.0
    
    last_ball_x, last_ball_y = home_x, home_y
    frames_since_seen = 0 # Using frames instead of time for sync accuracy
    TIMEOUT_FRAMES = int(RETURN_TIMEOUT * fps)

    print(f"Rendering {render_frames} frame(s). This will take time...")
    print(f"Settings: weights={args.weights} class={args.ball_class} imgsz={args.imgsz} "
          f"detect_every={args.detect_every} encoder={args.encoder}")
    
    frame_idx = 0
    t0 = time.perf_counter()
    while True:
        if frame_idx >= render_frames:
            break
        ret, frame = cap.read()
        if not ret: break # End of video

        ball_found = False
        should_detect = (frame_idx % max(1, args.detect_every)) == 0
        if should_detect:
            results = model(frame, classes=[args.ball_class], device=args.device,
                            verbose=False, imgsz=args.imgsz)
            if len(results[0].boxes) > 0:
                confs = results[0].boxes.conf
                box = results[0].boxes[int(confs.argmax())]
                if box.conf[0] > args.conf:
                    bx, by, bw, bh = box.xywh[0].tolist()
                    ball_found = True
                    last_ball_x, last_ball_y = bx, by
                    frames_since_seen = 0
                else:
                    frames_since_seen += 1
            else:
                frames_since_seen += 1

        # 2. Target Logic
        target_x, target_y = home_x, home_y
        target_w = w_wide 

        if ball_found or frames_since_seen < TIMEOUT_FRAMES:
            target_x, target_y = last_ball_x, last_ball_y
            
            # Zoom Logic
            dist_x = abs(get_shortest_delta(home_x, target_x, width))
            max_dist = width / 4 
            ratio = min(dist_x / max_dist, 1.0) 
            target_w = w_wide - (ratio * (w_wide - w_zoom))
            
        # 3. Physics
        delta_x = get_shortest_delta(cam_x, target_x, width)
        delta_y = target_y - cam_y
        vel_x = (vel_x + (delta_x * SPRING_TENSION)) * SPRING_FRICTION
        vel_y = (vel_y + (delta_y * SPRING_TENSION)) * SPRING_FRICTION
        cam_x = (cam_x + vel_x) % width
        cam_y += vel_y

        delta_w = target_w - cam_w
        vel_w = (vel_w + (delta_w * ZOOM_TENSION)) * ZOOM_FRICTION
        cam_w += vel_w
        cam_w = max(640, min(width, cam_w))

        # 4. Render
        crop_h = cam_w * (9/16)
        crop_img = get_seamless_crop(frame, cam_x, cam_y, cam_w, crop_h, width, height)
        final_output = cv2.resize(crop_img, OUTPUT_SIZE, interpolation=cv2.INTER_LINEAR)
        out.write(final_output)

        # Progress Bar
        frame_idx += 1
        if frame_idx % 30 == 0:
            progress = (frame_idx / render_frames) * 100
            print(f"Rendering: {progress:.1f}% ({frame_idx}/{render_frames})", end='\r')

        # Optional: Show preview (Comment out to speed up rendering)
        # cv2.imshow("Rendering...", cv2.resize(final_output, (1024, 576)))
        # cv2.waitKey(1)

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    elapsed = time.perf_counter() - t0
    print(f"\nRender elapsed: {elapsed:.2f}s ({frame_idx / max(elapsed, 0.001):.2f} fps)")
    print("\n✅ Video Rendering Complete.")

    # --- AUDIO MERGING ---
    if args.encoder == "ffmpeg":
        print(f"Success! Final file saved as: {FINAL_OUTPUT_FILE}")
        sys.exit(0)

    print("🔊 Merging Audio from source...")
    try:
        # ffmpeg command: -i temp_video -i original_video -c copy -map 0:v -map 1:a output
        command = [
            'ffmpeg', '-y', 
            '-i', TEMP_VIDEO_FILE, 
            '-i', INPUT_VIDEO, 
            '-c', 'copy',          # Copy streams (no re-encoding = fast)
            '-map', '0:v:0',       # Take Video from Input 0 (Temp File)
            '-map', '1:a:0?',      # Take Audio from Input 1 if present
            '-shortest',           # Stop when the shortest stream ends
            FINAL_OUTPUT_FILE
        ]
        subprocess.run(command, check=True)
        print(f"🎉 Success! Final file saved as: {FINAL_OUTPUT_FILE}")
        
        # Cleanup temp file
        os.remove(TEMP_VIDEO_FILE)
        
    except FileNotFoundError:
        print("❌ Error: FFmpeg not found in PATH. Audio was not merged.")
        print(f"Your video is saved as {TEMP_VIDEO_FILE} (Silent).")
        print("Install FFmpeg to enable automatic audio merging.")
    except Exception as e:
        print(f"❌ Error during audio merge: {e}")
