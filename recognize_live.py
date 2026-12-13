import json
import time
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_FILE = "sign_model.json"
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

# Settings for smooth & accurate real-time recognition
CONFIDENCE_THRESHOLD = 0.55
HOLD_DURATION_SEC = 0.8
COOLDOWN_SEC = 1.0

with open(MODEL_FILE, "r", encoding="utf-8") as f:
    model_data = json.load(f)

labels = model_data["labels"]
prototypes = model_data["prototypes"]


def predict_gesture(vec):
    best_label = "UNKNOWN"
    best_score = 0.0
    for lbl in labels:
        mean_v = np.array(prototypes[lbl]["mean"], dtype=float)
        std_v = np.array(prototypes[lbl]["std"], dtype=float)
        dist = np.sqrt(np.mean(((vec - mean_v) / std_v) ** 2))
        sim = 1.0 / (1.0 + dist)
        if sim > best_score:
            best_score = sim
            best_label = lbl

    if best_score < CONFIDENCE_THRESHOLD:
        return "UNKNOWN", best_score
    return best_label, best_score


base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)

cap = cv2.VideoCapture(0)
start_time = time.time()

candidate_label = None
candidate_start = None
last_committed_label = None
last_commit_time = 0.0
sentence_words = []

print("Controls:")
print("  Hold a gesture (~0.8s) -> Add word to sentence")
print("  b -> Remove last word")
print("  c -> Clear sentence")
print("  q -> Quit")

with vision.HandLandmarker.create_from_options(options) as landmarker:
    while True:
        success, frame = cap.read()
        if not success:
            print("Webcam open panna mudiyala")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        timestamp_ms = int((time.time() - start_time) * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        pred_label = "NO HAND"
        confidence = 0.0
        hold_progress = 0.0
        now = time.time()

        if result.hand_landmarks:
            hand_landmarks = result.hand_landmarks[0]
            points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]

            for start_idx, end_idx in HAND_CONNECTIONS:
                cv2.line(frame, points[start_idx], points[end_idx], (0, 255, 0), 2)
            for px, py in points:
                cv2.circle(frame, (px, py), 4, (0, 0, 255), -1)

            wx, wy, wz = hand_landmarks[0].x, hand_landmarks[0].y, hand_landmarks[0].z
            coords = []
            for lm in hand_landmarks:
                coords.extend([lm.x - wx, lm.y - wy, lm.z - wz])

            pred_label, confidence = predict_gesture(np.array(coords, dtype=float))

            if pred_label != "UNKNOWN":
                if pred_label == candidate_label:
                    elapsed = now - candidate_start
                    hold_progress = min(1.0, elapsed / HOLD_DURATION_SEC)

                    can_commit = (
                        elapsed >= HOLD_DURATION_SEC
                        and (now - last_commit_time) >= COOLDOWN_SEC
                        and not (
                            pred_label == last_committed_label
                            and (now - last_commit_time) < 1.8
                        )
                    )
                    if can_commit:
                        sentence_words.append(pred_label)
                        last_committed_label = pred_label
                        last_commit_time = now
                        candidate_start = now
                        hold_progress = 0.0
                else:
                    candidate_label = pred_label
                    candidate_start = now
            else:
                candidate_label = None
                candidate_start = None
        else:
            candidate_label = None
            candidate_start = None

        # Top HUD panel
        cv2.rectangle(frame, (0, 0), (w, 125), (25, 25, 25), -1)
        color = (0, 255, 180) if pred_label not in ("UNKNOWN", "NO HAND") else (0, 180, 255)
        cv2.putText(
            frame,
            f"Gesture: {pred_label} ({confidence * 100:.1f}%)",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
        )

        # Hold progress bar
        bar_x, bar_y, bar_w, bar_h = 15, 50, 260, 18
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (90, 90, 90), 2)
        fill_w = int(bar_w * hold_progress)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), (0, 220, 120), -1)
        cv2.putText(
            frame,
            "Hold to add",
            (bar_x + bar_w + 12, bar_y + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (220, 220, 220),
            1,
        )

        # Sentence bar at top
        sentence_text = " ".join(sentence_words) if sentence_words else "(Show a gesture to build text...)"
        cv2.putText(
            frame,
            f"Text: {sentence_text}",
            (15, 102),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 0),
            2,
        )

        # Bottom controls hint
        cv2.putText(
            frame,
            "Keys: [b] Undo  [c] Clear  [q] Quit",
            (15, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (240, 240, 240),
            2,
        )

        cv2.imshow("SignBridge - Real-Time Sign to Text", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            sentence_words.clear()
            last_committed_label = None
        elif key == ord("b") and sentence_words:
            sentence_words.pop()

cap.release()
cv2.destroyAllWindows()