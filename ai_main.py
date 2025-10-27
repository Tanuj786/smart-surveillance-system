import os
import cv2
import numpy as np
import pandas as pd
from datetime import datetime
from ultralytics import YOLO
import pygame
import time
import requests









# -----------------------------
# CONFIG
# -----------------------------
VIDEO_PATH = r"D:\queue_analysis\WhatsApp Video 2025-09-11 at 16.31.52_204c0680.mp4"
MODEL_PATH = "yolov8n.pt"   # YOLO Nano for speed
CONFIDENCE = 0.45
TRACKER_NAME = "bytetrack.yaml"
ALERT_SOUND_PATH = r"C:\Users\Tanuj Singh\OneDrive\Desktop\alert-369027.mp3"
FRAME_SKIP = 1              # Run detection every n frames
MAX_FPS = 25                # Target FPS for display throttling

# -----------------------------
# SOUND ALERT
# -----------------------------
pygame.mixer.init()
try:
    
    alert_sound = pygame.mixer.Sound(ALERT_SOUND_PATH)
    print("[INFO] Alert sound loaded successfully.")
except Exception as e:
    alert_sound = None
    print(f"[WARNING] Failed to load alert sound: {e}")

def play_alert():
    if alert_sound and not pygame.mixer.get_busy():
        try:
            alert_sound.play()
        except Exception as e:
            print("[ERROR] Sound play failed:", e)

# -----------------------------
# VIDEO SETUP
# -----------------------------
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise FileNotFoundError(f"Could not open video: {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
ret, first_frame = cap.read()
if not ret:
    cap.release()
    raise RuntimeError("Could not read first frame from video.")

# -----------------------------
# DRAW INTRUSION LINE
# -----------------------------
line_points = []
drawing_done = False
temp_frame = first_frame.copy()

def draw_line(event, x, y, flags, param):
    global line_points, drawing_done
    if event == cv2.EVENT_LBUTTONDOWN:
        line_points.append((x, y))
        if len(line_points) == 2:
            drawing_done = True

cv2.namedWindow("Draw Intrusion Line")
cv2.setMouseCallback("Draw Intrusion Line", draw_line)
print("Draw Intrusion Line: Click two points to create the line.")
while True:
    frame_copy = temp_frame.copy()
    if len(line_points) == 1:
        cv2.circle(frame_copy, line_points[0], 5, (0, 255, 0), -1)
    elif len(line_points) == 2:
        cv2.line(frame_copy, line_points[0], line_points[1], (0, 0, 255), 3)
    cv2.imshow("Draw Intrusion Line", frame_copy)
    if drawing_done:
        break
    if cv2.waitKey(1) & 0xFF == ord('q'):
        raise SystemExit("Line selection cancelled.")
cv2.destroyWindow("Draw Intrusion Line")
print(f"[INFO] Intrusion line set between {line_points[0]} and {line_points[1]}")

# -----------------------------
# HELPER FUNCTIONS
# -----------------------------
def get_side(p, line_p1, line_p2):
    """Return which side of the line the point is on."""
    return np.sign((line_p2[0]-line_p1[0])*(p[1]-line_p1[1]) - (line_p2[1]-line_p1[1])*(p[0]-line_p1[0]))

# -----------------------------
# MODEL + TRACKER + STATE
# -----------------------------
model = YOLO(MODEL_PATH)
person_last_pos = {}
intrusion_log = []

# FPS control setup
frame_idx = 0
frame_time_target = 1.0 / MAX_FPS
fps_smooth = 0.0
fps_alpha = 0.9  # for smooth FPS average

print("\n[INFO] Starting intrusion detection...")

stream = model.track(
    source=VIDEO_PATH,
    conf=CONFIDENCE,
    classes=[0],       # person class
    tracker=TRACKER_NAME,
    stream=True
)

# -----------------------------
# PROCESS VIDEO STREAM
# -----------------------------
while True:
    start_time = time.time()
    try:
        result = next(stream)
    except StopIteration:
        break

    frame_idx += 1
    video_time = frame_idx / fps
    frame = result.orig_img

    # Skip frames to increase performance
    if frame_idx % FRAME_SKIP != 0:
        cv2.imshow("Line Intrusion Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    # -----------------------------
    # DETECTION & TRACKING
    # -----------------------------
    if result.boxes is not None and len(result.boxes) > 0:
        xyxy = result.boxes.xyxy.cpu().numpy()
        ids = result.boxes.id.cpu().numpy()

        for i, box in enumerate(xyxy):
            x1, y1, x2, y2 = map(int, box[:4])
            pid = int(ids[i])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            current_side = get_side((cx, cy), line_points[0], line_points[1])
            prev_side = person_last_pos.get(pid)

            # Detect crossing event
            if prev_side is not None and current_side != prev_side:
                direction = "Left→Right" if prev_side < current_side else "Right→Left"
                play_alert()  # 🔊 alert
                print(f"[ALERT] Person {pid} crossed line at {video_time:.2f}s ({direction})")
                intrusion_log.append({
                    "person_id": pid,
                    "time_sec": round(video_time, 2),
                    "direction": direction
                })

            person_last_pos[pid] = current_side

            # Draw box + center
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 200), 2)
            cv2.circle(frame, (cx, cy), 4, (255, 255, 255), -1)
            cv2.putText(frame, f"ID:{pid}", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Draw intrusion line
    cv2.line(frame, line_points[0], line_points[1], (0, 0, 255), 3)
    cv2.putText(frame, "Intrusion Line", (line_points[0][0], line_points[0][1]-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    # -----------------------------
    # FPS THROTTLING & PERFORMANCE MONITORING
    # -----------------------------
    elapsed = time.time() - start_time
    current_fps = 1.0 / elapsed if elapsed > 0 else 0.0
    fps_smooth = fps_alpha * fps_smooth + (1 - fps_alpha) * current_fps


    # Show frame
    cv2.imshow("Line Intrusion Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    # Sleep to maintain target FPS
    sleep_time = frame_time_target - elapsed
    if sleep_time > 0:
        time.sleep(sleep_time)

cv2.destroyAllWindows()

# -----------------------------
# SAVE LOG TO CSV
# -----------------------------
if intrusion_log:
    df = pd.DataFrame(intrusion_log)
    output_file = f"intrusion_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(output_file, index=False)
    print(f"\n[INFO] Intrusion log saved: {output_file}")
else:
    print("\n[INFO] No intrusions detected.")
