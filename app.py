from flask import Flask, request, jsonify, render_template
import base64
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from mediapipe import solutions
from werkzeug.utils import secure_filename
import os
import logging

logging.basicConfig(level=logging.INFO)
app = Flask(__name__)

# ==============================
# Config & Paths
# ==============================
MODEL_PATH = "Model/sign_language_model_cnn.h5"
LABELS_PATH = "Model/class_indices.csv"
UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ==============================
# Load model & infer input size
# ==============================
model = load_model(MODEL_PATH)
_, in_h, in_w, in_c = model.input_shape
logging.info(f"Model expects input: {in_h}x{in_w}x{in_c}")

# ==============================
# Load class labels with auto-detect
# ==============================
class_labels = {}
with open(LABELS_PATH, 'r') as f:
    header = next(f).strip().split(',')
    for line in f:
        parts = line.strip().split(',')
        if len(parts) != 2:
            continue
        if header[0].lower() in ('index', 'id'):  # index first
            index, label = parts
        else:  # label first
            label, index = parts
        class_labels[int(index)] = label

logging.info(f"Loaded {len(class_labels)} labels")

# ==============================
# Helper functions
# ==============================
def preprocess_bgr_image(bgr_img):
    """Resize to model input size, normalize, add batch dim."""
    if bgr_img is None or bgr_img.size == 0:
        raise ValueError("Empty image for preprocessing")
    resized = cv2.resize(bgr_img, (in_w, in_h))
    arr = resized.astype(np.float32) / 255.0
    if in_c == 1:
        arr = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        arr = np.expand_dims(arr, -1)
    arr = np.expand_dims(arr, 0)
    return arr

def predict_image(bgr_img):
    """Run model prediction and return index, confidence, label."""
    x = preprocess_bgr_image(bgr_img)
    preds = model.predict(x)
    idx = int(np.argmax(preds))
    conf = float(np.max(preds))
    label = class_labels.get(idx, f"Class {idx}")
    return idx, conf, label

# ==============================
# Routes
# ==============================
@app.route("/")
def home():
    return render_template("home.html")

@app.route("/form", methods=["GET", "POST"])
def form():
    if request.method == "POST":
        name = request.form.get("name")
        email = request.form.get("email")
        return f"Thank you, {name}! We have received your email: {email}."
    return render_template("form.html")

@app.route("/imageDemo", methods=["GET", "POST"])
def imageDemo():
    if request.method == "POST":
        file = request.files.get("image")
        if file and file.filename:
            filename = secure_filename(file.filename)
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)

            bgr = cv2.imread(filepath)
            if bgr is None:
                return render_template("imageDemo.html", error="Invalid image")

            idx, conf, label = predict_image(bgr)
            return render_template(
                "imageDemo.html",
                image_url=filepath,
                class_index=idx,
                confidence=conf,
                alphabet=label
            )
    return render_template("imageDemo.html")

# ==============================
# Live Demo with MediaPipe
# ==============================
mp_hands = solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

@app.route("/liveDemo", methods=["GET", "POST"])
def liveDemo():
    if request.method == 'POST':
        data = (request.json or {}).get('image')
        if not data or ',' not in data:
            return jsonify({'processed_frame': '', 'class_index': 'Error', 'confidence': 0.0})

        try:
            image_data = base64.b64decode(data.split(',')[1])
        except Exception:
            return jsonify({'processed_frame': '', 'class_index': 'Error', 'confidence': 0.0})

        np_arr = np.frombuffer(image_data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({'processed_frame': '', 'class_index': 'Error', 'confidence': 0.0})

        results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        pred_label, confidence = "No hand detected", 0.0

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                h, w, _ = frame.shape
                xs = [lm.x * w for lm in hand_landmarks.landmark]
                ys = [lm.y * h for lm in hand_landmarks.landmark]
                min_x, max_x = int(min(xs)), int(max(xs))
                min_y, max_y = int(min(ys)), int(max(ys))

                # Make square bounding box
                cx, cy = (min_x + max_x) // 2, (min_y + max_y) // 2
                size = max(max_x - min_x, max_y - min_y)
                size = max(size, 80)
                min_x = max(cx - size // 2, 0)
                min_y = max(cy - size // 2, 0)
                max_x = min(cx + size // 2, w)
                max_y = min(cy + size // 2, h)

                hand_img = frame[min_y:max_y, min_x:max_x]
                idx, conf, label = predict_image(hand_img)
                pred_label, confidence = label, conf

                # Draw box
                cv2.rectangle(frame, (min_x, min_y), (max_x, max_y), (0, 255, 0), 2)
                cv2.putText(frame, f"{label} ({conf*100:.1f}%)", (min_x, min_y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        _, buffer = cv2.imencode('.jpg', frame)
        processed_frame = base64.b64encode(buffer).decode('utf-8')

        return jsonify({
            'processed_frame': 'data:image/jpeg;base64,' + processed_frame,
            'class_index': pred_label,
            'confidence': confidence
        })

    return render_template("liveDemo.html")

if __name__ == "__main__":
    app.run(debug=True)
