import csv
import os
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_TASK_FILE = "hand_landmarker.task"
CSV_FILE = "dataset.csv"
SAMPLES_PER_GESTURE = 20  # ஒவ்வொரு சைகைக்கும் எத்தனை sample வேணுமோ (20 போதும்)

GESTURES_30 = [
    "HELLO", "THANKS", "PLEASE", "SORRY", "GOODBYE",
    "YES", "NO", "OK", "GOOD", "BAD",
    "HELP", "WATER", "FOOD", "STOP", "WAIT",
    "COME", "GO", "CALL", "OPEN", "CLOSE",
    "LOOK", "WHAT", "WHERE", "WHY", "I",
    "YOU", "HAPPY", "SAD", "LOVE", "READY",
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

file_exists = os.path.exists(CSV_FILE) and os.path.getsize(CSV_FILE) > 0
if not file_exists:
    headers = []
    for i in range(21):
        headers.extend([f"x{i}", f"y{i}", f"z{i}"])
    headers.append("label")
    with open(CSV_FILE, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)

base_options = python.BaseOptions(model_asset_path=MODEL_TASK_FILE)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)

cap = cv2.VideoCapture(0)
start_time = time.time()

gesture_idx = 0
gesture_saved = 0
total_saved = 0
auto_capture = True
last_capture_time = 0.0
capture_interval = 0.15  # 0.15 வினாடிக்கு ஒரு sample தானா சேவ் ஆகும்

print("=== SignBridge 30-Gesture Fast Collector ===")
print("கையை கேமரா முன்னாடி காட்டுங்க. ஒவ்வொரு சைகைக்கும் 20 samples தானா சேவ் ஆகும்!")
print("Controls: [a] = Auto/Manual toggle | [s] = Manual save | [k] = Skip gesture | [q] = Quit")

with vision.HandLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened() and gesture_idx < len(GESTURES_30):
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        timestamp_ms = int((time.time() - start_time) * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        current_label = GESTURES_30[gesture_idx]
        hand_coords = None

        if result.hand_landmarks:
            hand_landmarks = result.hand_landmarks[0]
            points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]

            for s_idx, e_idx in HAND_CONNECTIONS:
                cv2.line(frame, points[s_idx], points[e_idx], (0, 255, 0), 2)
            for px, py in points:
                cv2.circle(frame, (px, py), 4, (0, 0, 255), -1)

            wx, wy, wz = hand_landmarks[0].x, hand_landmarks[0].y, hand_landmarks[0].z
            coords = []
            for lm in hand_landmarks:
                coords.extend([lm.x - wx, lm.y - wy, lm.z - wz])
            hand_coords = coords

            now = time.time()
            if auto_capture and (now - last_capture_time) >= capture_interval:
                with open(CSV_FILE, mode="a", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(hand_coords + [current_label])
                gesture_saved += 1
                total_saved += 1
                last_capture_time = now

                if gesture_saved >= SAMPLES_PER_GESTURE:
                    print(f"[DONE] {current_label} ({gesture_saved} samples) | Progress: {gesture_idx + 1}/30")
                    gesture_idx += 1
                    gesture_saved = 0
                    time.sleep(0.5)  # அடுத்த சைகைக்கு கையை மாத்த 0.5 வினாடி இடைவெளி

        display_label = GESTURES_30[gesture_idx] if gesture_idx < len(GESTURES_30) else "DONE"
        mode_text = "AUTO" if auto_capture else "MANUAL"

        cv2.rectangle(frame, (0, 0), (w, 95), (20, 20, 20), -1)
        cv2.putText(
            frame,
            f"[{gesture_idx + 1}/30] SHOW GESTURE: {display_label}",
            (15, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            f"Samples: {gesture_saved}/{SAMPLES_PER_GESTURE} | Total: {total_saved} | Mode: {mode_text}",
            (15, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 120),
            2,
        )
        cv2.putText(
            frame,
            "a: Auto/Manual | s: Save | k: Skip | q: Quit",
            (15, 88),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 220, 220),
            1,
        )

        cv2.imshow("SignBridge - All 30 Gestures Collector", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("a"):
            auto_capture = not auto_capture
        elif key == ord("k"):
            print(f"[SKIPPED] {current_label}")
            gesture_idx += 1
            gesture_saved = 0
        elif key == ord("s") and hand_coords is not None:
            with open(CSV_FILE, mode="a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(hand_coords + [current_label])
            gesture_saved += 1
            total_saved += 1
            if gesture_saved >= SAMPLES_PER_GESTURE:
                gesture_idx += 1
                gesture_saved = 0

cap.release()
cv2.destroyAllWindows()
print(f"\nFinished! Total samples collected this run: {total_saved}")