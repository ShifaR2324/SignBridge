# 🤟 SignBridge Studio — AI Hand Gesture Recognition & Sentence Builder

SignBridge Studio is a computer vision and AI application that detects hand gestures and converts them into readable text and live sentences[span_1](start_span)[span_1](end_span).

---

## ✨ Key Features

* **Live Camera Hand Gesture Detector:** Captures hand photos through the browser camera and tracks hand skeletons using MediaPipe `HandLandmarker`[span_2](start_span)[span_2](end_span)[span_3](start_span)[span_3](end_span).
* **Live Sentence Composer:** Builds sentences from detected gestures, supports undoing the last item (`Undo Last`), clearing everything (`Clear All`), and exporting/downloading the composed text[span_4](start_span)[span_4](end_span)[span_5](start_span)[span_5](end_span).
* **Quick Gesture Composer & Gesture Deck:** Lets users append gesture words manually using a dropdown selector or quick gesture buttons (`BAD`, `COME`, `GOOD`, `HELLO`, `LOOK`, `OK`, `HELP`, etc.)[span_6](start_span)[span_6](end_span)[span_7](start_span)[span_7](end_span).
* **Dataset & Model Telemetry:** Displays trained gestures and sample counts from `dataset.csv`[span_8](start_span)[span_8](end_span).
* **Local Real-Time Webcam Script (`recognize_live.py`):** Runs real-time hand gesture recognition using a local webcam[span_9](start_span)[span_9](end_span).

---

## 🛠️ Tech Stack

* **Language:** Python[span_10](start_span)[span_10](end_span)
* **Web Framework:** Streamlit[span_11](start_span)[span_11](end_span)
* **Computer Vision & Hand Tracking:** OpenCV (`opencv-python-headless`), MediaPipe (`HandLandmarker`)[span_12](start_span)[span_12](end_span)
* **Data & Numerical Processing:** NumPy, Pandas[span_13](start_span)[span_13](end_span)
* **Cloud Deployment:** Streamlit Community Cloud (`signbridge-studio.streamlit.app`)[span_14](start_span)[span_14](end_span)[span_15](start_span)[span_15](end_span)

---

## 📁 Project Structure

```text
Sign_Bridge/
├── app.py                 # Streamlit web application & camera gesture detector
├── recognize_live.py      # Local real-time webcam gesture recognition script
├── collect_data.py        # Script to collect hand landmark gesture samples
├── train_model.py         # Script to train the gesture classification model
├── sign_model.json        # Trained gesture model file
├── hand_landmarker.task   # MediaPipe HandLandmarker task model
├── dataset.csv            # Collected hand gesture dataset
├── requirements.txt       # Python dependencies
├── packages.txt           # Linux system packages for Streamlit Cloud
└── README.md              # Project documentation
```

---

## 🚀 Local Setup & Run

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/ShifaR2324/SignBridge.git](https://github.com/ShifaR2324/SignBridge.git)
   cd SignBridge
   ```

2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit web app locally:**
   ```bash
   streamlit run app.py
   ```

4. **Run local real-time webcam recognition:**
   ```bash
   python recognize_live.py
   ```

---

## ☁️ Live App & Repository

* **Live App:** [https://signbridge-studio.streamlit.app](https://signbridge-studio.streamlit.app)[span_16](start_span)[span_16](end_span)[span_17](start_span)[span_17](end_span)
* **GitHub Repository:** [https://github.com/ShifaR2324/SignBridge](https://github.com/ShifaR2324/SignBridge)

---

## 📌 Deployment Notes

* `packages.txt` includes Linux system libraries (`libgl1`, `libegl1`, `libgles2`, `libglib2.0-0`, `libgomp1`) required by OpenCV and MediaPipe on Streamlit Cloud.
* Make sure `sign_model.json` and `hand_landmarker.task` are present in the repository so the vision engine and gesture classifier load properly.
*
