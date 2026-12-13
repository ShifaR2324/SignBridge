import json
import os
from datetime import datetime
import pandas as pd
import streamlit as st

MODEL_FILE = "sign_model.json"
CSV_FILE = "dataset.csv"

st.set_page_config(
    page_title="SignBridge Studio | AI Gesture Suite",
    page_icon="🤟",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top left, #111827 0%, #090d16 55%, #05070d 100%);
            color: #f8fafc;
        }
        .hero-banner {
            background: linear-gradient(135deg, rgba(30, 41, 59, 0.85), rgba(15, 23, 42, 0.92));
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 20px;
            padding: 24px 28px;
            margin-bottom: 20px;
            box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45);
        }
        .hero-title {
            font-size: 2.1rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            background: linear-gradient(90deg, #38bdf8, #818cf8, #f472b6);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
        }
        .hero-sub {
            color: #94a3b8;
            font-size: 0.98rem;
            margin-top: 6px;
        }
        .glass-card {
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 18px;
            padding: 20px;
            margin-bottom: 16px;
            backdrop-filter: blur(12px);
        }
        .metric-box {
            background: rgba(30, 41, 59, 0.55);
            border: 1px solid rgba(99, 102, 241, 0.28);
            border-radius: 14px;
            padding: 14px 16px;
            text-align: center;
        }
        .metric-val {
            font-size: 1.55rem;
            font-weight: 700;
            color: #38bdf8;
        }
        .metric-lbl {
            font-size: 0.78rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }
        .sentence-canvas {
            background: linear-gradient(145deg, rgba(2, 6, 23, 0.95), rgba(15, 23, 42, 0.9));
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 16px;
            padding: 22px;
            min-height: 120px;
            font-size: 1.45rem;
            font-weight: 600;
            color: #f1f5f9;
            line-height: 1.6;
        }
        .pill-badge {
            display: inline-block;
            padding: 5px 12px;
            margin: 3px;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
            background: rgba(56, 189, 248, 0.14);
            border: 1px solid rgba(56, 189, 248, 0.35);
            color: #bae6fd;
        }
        .status-pill {
            display: inline-block;
            padding: 5px 14px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            background: rgba(16, 185, 129, 0.16);
            border: 1px solid rgba(16, 185, 129, 0.45);
            color: #6ee7b7;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_model_info(path: str):
    if not os.path.exists(path):
        return {}, []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            prototypes = data.get("prototypes", data)
            if isinstance(prototypes, dict) and prototypes:
                labels = sorted(list(prototypes.keys()))
                return data, labels
            keys = [k for k in data.keys() if not k.startswith("_")]
            return data, sorted(keys)
    except Exception:
        pass
    return {}, []


def load_dataset_stats(path: str):
    if not os.path.exists(path):
        return 0, {}
    try:
        df = pd.read_csv(path)
        if "label" in df.columns and len(df) > 0:
            counts = df["label"].value_counts().to_dict()
            return int(len(df)), counts
    except Exception:
        pass
    return 0, {}


model_data, model_labels = load_model_info(MODEL_FILE)
total_samples, label_counts = load_dataset_stats(CSV_FILE)

if "words" not in st.session_state:
    st.session_state.words = []
if "history" not in st.session_state:
    st.session_state.history = []
if "last_updated" not in st.session_state:
    st.session_state.last_updated = "—"


def add_gesture_word(word: str):
    clean = word.strip().upper()
    if not clean:
        return
    st.session_state.words.append(clean)
    st.session_state.history.append(
        {"word": clean, "time": datetime.now().strftime("%H:%M:%S")}
    )
    st.session_state.last_updated = datetime.now().strftime("%H:%M:%S")


with st.sidebar:
    st.markdown("### ⚡ Control Deck")
    st.markdown('<span class="status-pill">● MODEL READY</span>', unsafe_allow_html=True)
    st.caption("Local webcam tracking runs via `recognize_live.py` for full hardware FPS.")

    st.divider()
    st.markdown("### 🎛️ Quick Gesture Composer")
    available_choices = model_labels if model_labels else [
        "HELLO", "THANKS", "PLEASE", "SORRY", "GOODBYE",
        "YES", "NO", "OK", "GOOD", "BAD",
        "HELP", "WATER", "FOOD", "STOP", "WAIT",
        "COME", "GO", "CALL", "OPEN", "CLOSE",
        "LOOK", "WHAT", "WHERE", "WHY", "I",
        "YOU", "HAPPY", "SAD", "LOVE", "READY",
    ]
    selected_gesture = st.selectbox("Select Gesture", options=available_choices)
    if st.button("➕ Append to Sentence", use_container_width=True, type="primary"):
        add_gesture_word(selected_gesture)
        st.rerun()

    st.divider()
    st.markdown("### 🗂️ Workspace Files")
    for fname in [
        "app.py",
        "collect_data.py",
        "train_model.py",
        "recognize_live.py",
        "dataset.csv",
        "sign_model.json",
        "hand_landmarker.task",
    ]:
        exists = os.path.exists(fname)
        st.write(f"{'✅' if exists else '⚪'} `{fname}`")

st.markdown(
    """
    <div class="hero-banner">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
            <div>
                <h1 class="hero-title">SignBridge Studio</h1>
                <p class="hero-sub">Elite Vision Gesture Suite • MediaPipe HandLandmarker • Real-Time Sentence Builder</p>
            </div>
            <span class="status-pill">● STUDIO EDITION v2.0</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        f"""
        <div class="metric-box">
            <div class="metric-val">{len(available_choices)}</div>
            <div class="metric-lbl">Trained Gestures</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f"""
        <div class="metric-box">
            <div class="metric-val">{total_samples}</div>
            <div class="metric-lbl">Dataset Samples</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f"""
        <div class="metric-box">
            <div class="metric-val">{len(st.session_state.words)}</div>
            <div class="metric-lbl">Words in Sentence</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        f"""
        <div class="metric-box">
            <div class="metric-val">{st.session_state.last_updated}</div>
            <div class="metric-lbl">Last Activity</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

left_col, right_col = st.columns([1.45, 1.0], gap="large")

with left_col:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### 📝 Live Sentence Composer")
    sentence_text = " ".join(st.session_state.words)
    display_sentence = sentence_text if sentence_text else "Your composed gesture sentence will appear here..."
    st.markdown(
        f'<div class="sentence-canvas">{display_sentence}</div>',
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        if st.button("↩️ Undo Last", use_container_width=True) and st.session_state.words:
            st.session_state.words.pop()
            st.session_state.last_updated = datetime.now().strftime("%H:%M:%S")
            st.rerun()
    with b2:
        if st.button("🗑️ Clear All", use_container_width=True):
            st.session_state.words = []
            st.session_state.history = []
            st.session_state.last_updated = datetime.now().strftime("%H:%M:%S")
            st.rerun()
    with b3:
        st.download_button(
            label="⬇️ Export .TXT",
            data=sentence_text if sentence_text else "",
            file_name="signbridge_transcript.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with b4:
        st.caption(f"Chars: {len(sentence_text)}")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### 🕒 Gesture Timeline History")
    if st.session_state.history:
        pills_html = "".join(
            f'<span class="pill-badge">{item["word"]} <small style="opacity:0.75;">({item["time"]})</small></span>'
            for item in reversed(st.session_state.history[-18:])
        )
        st.markdown(pills_html, unsafe_allow_html=True)
    else:
        st.caption("No gestures logged yet. Click any gesture chip on the right or use the sidebar.")
    st.markdown("</div>", unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### ✋ Gesture Deck (Click to Add)")
    cols_per_row = 3
    for i in range(0, len(available_choices), cols_per_row):
        row_items = available_choices[i : i + cols_per_row]
        grid_cols = st.columns(cols_per_row)
        for idx, g_name in enumerate(row_items):
            with grid_cols[idx]:
                if st.button(g_name, key=f"chip_{g_name}", use_container_width=True):
                    add_gesture_word(g_name)
                    st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

with st.expander("📊 Dataset & Model Telemetry"):
    if label_counts:
        stats_df = pd.DataFrame(
            [{"Gesture": k, "Samples": v} for k, v in sorted(label_counts.items())]
        )
        st.dataframe(stats_df, use_container_width=True, hide_index=True)
    else:
        st.info("`dataset.csv` sample counts will appear here once loaded.")