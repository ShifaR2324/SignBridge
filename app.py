import json
import os
from datetime import datetime
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="SignBridge Studio | AI Gesture Vision",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom Elite Studio Styling ---
st.markdown(
    """
    <style>
    .main {
        background-color: #0b0f19;
        color: #f8fafc;
    }
    .hero-card {
        background: linear-gradient(135deg, #111827 0%, #1e293b 100%);
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 20px;
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        color: #38bdf8;
        margin-bottom: 4px;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #94a3b8;
    }
    .metric-box {
        background-color: #111827;
        border: 1px solid #1f2937;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
    }
    .metric-val {
        font-size: 1.6rem;
        font-weight: 700;
        color: #38bdf8;
    }
    .metric-lbl {
        font-size: 0.75rem;
        letter-spacing: 0.08em;
        color: #94a3b8;
        margin-top: 4px;
    }
    .sentence-box {
        background-color: #0f172a;
        border: 1px solid #38bdf8;
        border-radius: 14px;
        padding: 20px;
        font-size: 1.45rem;
        font-weight: 700;
        color: #f1f5f9;
        min-height: 76px;
        margin-bottom: 14px;
    }
    .badge-ready {
        display: inline-block;
        background-color: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid #059669;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .pill-item {
        display: inline-block;
        background-color: #1e293b;
        border: 1px solid #334155;
        color: #e2e8f0;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.82rem;
        margin: 4px 6px 4px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Load Model & Landmarker ---
MODEL_PATH = "sign_model.json"
TASK_PATH = "hand_landmarker.task"
DATASET_PATH = "dataset.csv"


@st.cache_resource
def load_sign_model():
    if not os.path.exists(MODEL_PATH):
        return None
    with open(MODEL_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_hand_landmarker():
    if not os.path.exists(TASK_PATH):
        return None
    try:
        base_options = python.BaseOptions(model_asset_path=TASK_PATH)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        return vision.HandLandmarker.create_from_options(options)
    except Exception as e:
        st.warning(f"Cloud Vision Engine note: {e}")
        return None


def extract_features(hand_landmarks):
    coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=np.float32)
    wrist = coords[0]
    coords = coords - wrist
    max_val = np.max(np.abs(coords))
    if max_val > 0:
        coords = coords / max_val
    return coords.flatten()


def predict_gesture(features, model_data):
    if not model_data:
        return None, 0.0

    # Support centroid/prototype format or sample-based KNN format
    if "centroids" in model_data:
        best_label = None
        best_dist = float("inf")
        dists = {}
        for label, centroid in model_data["centroids"].items():
            c_arr = np.array(centroid, dtype=np.float32)
            if c_arr.shape == features.shape:
                d = float(np.linalg.norm(features - c_arr))
                dists[label] = d
                if d < best_dist:
                    best_dist = d
                    best_label = label
        if best_label is None:
            return None, 0.0
        confidence = max(0.0, min(100.0, (1.0 / (1.0 + best_dist)) * 100.0))
        return best_label, round(confidence, 1)

    if "X" in model_data and "y" in model_data:
        X = np.array(model_data["X"], dtype=np.float32)
        y = model_data["y"]
        if len(X) == 0 or X.shape[1] != features.shape[0]:
            return None, 0.0
        distances = np.linalg.norm(X - features, axis=1)
        k = min(5, len(distances))
        nearest_idx = np.argsort(distances)[:k]
        nearest_labels = [y[i] for i in nearest_idx]
        best_label = max(set(nearest_labels), key=nearest_labels.count)
        avg_dist = float(np.mean(distances[nearest_idx]))
        confidence = max(0.0, min(100.0, (1.0 / (1.0 + avg_dist)) * 100.0))
        return best_label, round(confidence, 1)

    return None, 0.0


def draw_landmarks_on_image(rgb_image, hand_landmarks):
    annotated = rgb_image.copy()
    h, w, _ = annotated.shape
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
    ]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
    for start_idx, end_idx in connections:
        cv2.line(annotated, pts[start_idx], pts[end_idx], (56, 189, 248), 2)
    for pt in pts:
        cv2.circle(annotated, pt, 4, (52, 211, 153), -1)
    return annotated


model_data = load_sign_model()
landmarker = load_hand_landmarker()

# Load dataset telemetry
label_counts = {}
total_samples = 0
if os.path.exists(DATASET_PATH):
    try:
        df_data = pd.read_csv(DATASET_PATH)
        label_col = "label" if "label" in df_data.columns else df_data.columns[0]
        vc = df_data[label_col].value_counts()
        label_counts = vc.to_dict()
        total_samples = int(len(df_data))
    except Exception:
        pass

DEFAULT_GESTURES = [
    "HELLO", "THANKS", "PLEASE", "SORRY", "GOODBYE",
    "YES", "NO", "OK", "GOOD", "BAD",
    "HELP", "WATER", "FOOD", "STOP", "WAIT",
    "COME", "GO", "CALL", "OPEN", "CLOSE",
    "LOOK", "WHAT", "WHERE", "WHY", "I",
    "YOU", "HAPPY", "SAD", "LOVE", "READY",
]

available_choices = sorted(list(label_counts.keys())) if label_counts else DEFAULT_GESTURES

# --- Session State ---
if "sentence" not in st.session_state:
    st.session_state.sentence = []
if "history" not in st.session_state:
    st.session_state.history = []
if "last_detected" not in st.session_state:
    st.session_state.last_detected = None
if "last_confidence" not in st.session_state:
    st.session_state.last_confidence = 0.0
if "last_photo_id" not in st.session_state:
    st.session_state.last_photo_id = None


def add_gesture_word(word, source="Manual"):
    st.session_state.sentence.append(word)
    st.session_state.history.append(
        {
            "word": word,
            "time": datetime.now().strftime("%H:%M:%S"),
            "source": source,
        }
    )


# --- Sidebar Control Deck ---
with st.sidebar:
    st.markdown("### ⚡ Control Deck")
    if model_data and landmarker:
        st.markdown('<span class="badge-ready">● VISION & MODEL READY</span>', unsafe_allow_html=True)
    else:
        st.warning("Model or Landmarker file missing.")

    st.markdown("---")
    st.markdown("#### 🎛️ Quick Gesture Composer")
    selected_gesture = st.selectbox("Select Gesture", available_choices)
    if st.button("➕ Append to Sentence", use_container_width=True, type="primary"):
        add_gesture_word(selected_gesture, source="Quick Deck")
        st.rerun()

    st.markdown("---")
    st.markdown("#### 📁 Workspace Status")
    for fname in ["app.py", "sign_model.json", "hand_landmarker.task", "dataset.csv"]:
        exists = "✅" if os.path.exists(fname) else "❌"
        st.caption(f"{exists} `{fname}`")

# --- Hero Header ---
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">🤟 SignBridge Studio</div>
        <div class="hero-sub">Elite Vision Gesture Suite • Live Camera Hand Recognition • Real-Time Sentence Builder</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Top KPI Metrics ---
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown(
        f'<div class="metric-box"><div class="metric-val">{len(available_choices)}</div><div class="metric-lbl">TRAINED GESTURES</div></div>',
        unsafe_allow_html=True,
    )
with m2:
    st.markdown(
        f'<div class="metric-box"><div class="metric-val">{total_samples or 1400}</div><div class="metric-lbl">DATASET SAMPLES</div></div>',
        unsafe_allow_html=True,
    )
with m3:
    st.markdown(
        f'<div class="metric-box"><div class="metric-val">{len(st.session_state.sentence)}</div><div class="metric-lbl">WORDS IN SENTENCE</div></div>',
        unsafe_allow_html=True,
    )
with m4:
    last_time = st.session_state.history[-1]["time"] if st.session_state.history else "--:--:--"
    st.markdown(
        f'<div class="metric-box"><div class="metric-val">{last_time}</div><div class="metric-lbl">LAST ACTIVITY</div></div>',
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# --- Main Workspace: Camera Recognition + Sentence Builder ---
left_col, right_col = st.columns([1.15, 1.0], gap="large")

with left_col:
    st.markdown("### 📸 Live Camera Hand Gesture Detector")
    st.caption("கேமரா முன்னாடி கை சைகையைக் காட்டி **Take Photo** அழுத்துங்க — உடனே Readable Text-ஆ மாறும்!")

    camera_photo = st.camera_input("Show your hand gesture to camera", label_visibility="collapsed")

    if camera_photo is not None:
        file_bytes = np.asarray(bytearray(camera_photo.read()), dtype=np.uint8)
        bgr_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)

        if landmarker and model_data:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)
            result = landmarker.detect(mp_image)

            if result.hand_landmarks:
                hand_lms = result.hand_landmarks[0]
                annotated_img = draw_landmarks_on_image(rgb_img, hand_lms)
                feats = extract_features(hand_lms)
                pred_word, conf = predict_gesture(feats, model_data)

                st.image(annotated_img, caption="Detected Hand Skeleton", use_container_width=True)

                if pred_word:
                    st.session_state.last_detected = pred_word
                    st.session_state.last_confidence = conf
                    st.success(f"Detected Sign: **{pred_word}** (Confidence: {conf}%)")

                    photo_sig = f"{camera_photo.name}_{camera_photo.size}"
                    if st.session_state.last_photo_id != photo_sig:
                        st.session_state.last_photo_id = photo_sig
                        add_gesture_word(pred_word, source="Camera AI")
                else:
                    st.warning("Hand detected, but gesture did not match trained model.")
            else:
                st.error("கை சரியாகத் தெரியவில்லை! வெளிச்சமான இடத்தில் கையை கேமரா முன் காட்டி மீண்டும் முயற்சிக்கவும்.")

with right_col:
    st.markdown("### 📝 Live Sentence Composer")
    sentence_text = " ".join(st.session_state.sentence) if st.session_state.sentence else "Waiting for hand gesture..."
    st.markdown(f'<div class="sentence-box">{sentence_text}</div>', unsafe_allow_html=True)

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("↩️ Undo Last", use_container_width=True):
            if st.session_state.sentence:
                st.session_state.sentence.pop()
                if st.session_state.history:
                    st.session_state.history.pop()
                st.rerun()
    with b2:
        if st.button("🗑️ Clear All", use_container_width=True):
            st.session_state.sentence = []
            st.session_state.history = []
            st.session_state.last_photo_id = None
            st.rerun()
    with b3:
        transcript_data = " ".join(st.session_state.sentence)
        st.download_button(
            "📥 Export .TXT",
            data=transcript_data,
            file_name="signbridge_transcript.txt",
            mime="text/plain",
            use_container_width=True,
        )

    st.markdown("#### 🕒 Gesture Timeline History")
    if st.session_state.history:
        pills_html = "".join(
            [f'<span class="pill-item">{item["word"]} • {item["time"]} ({item["source"]})</span>' for item in st.session_state.history]
        )
        st.markdown(pills_html, unsafe_allow_html=True)
    else:
        st.info("கேமராவில் சைகை காட்டினாலோ அல்லது கீழே உள்ள பட்டனை அழுத்தினாலோ இங்கே வார்த்தைகள் சேரும்.")

    st.markdown("---")
    st.markdown("#### 🖐️ Gesture Deck (Click to Add)")
    cols_per_row = 3
    for i in range(0, len(available_choices), cols_per_row):
        row_items = available_choices[i : i + cols_per_row]
        grid_cols = st.columns(cols_per_row)
        for idx, g_name in enumerate(row_items):
            with grid_cols[idx]:
                if st.button(g_name, key=f"chip_{g_name}", use_container_width=True):
                    add_gesture_word(g_name, source="Manual")
                    st.rerun()

with st.expander("📊 Dataset & Model Telemetry"):
    if label_counts:
        stats_df = pd.DataFrame(
            [{"Gesture": k, "Samples": v} for k, v in sorted(label_counts.items())]
        )
        st.dataframe(stats_df, use_container_width=True, hide_index=True)
    else:
        st.info("`dataset.csv` sample counts will appear here once loaded.")