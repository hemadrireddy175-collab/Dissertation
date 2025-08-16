import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import os
import platform

# ----------------------------
# Load the trained model
# ----------------------------
model_path = "Model/CNN_MODEL_V3.h5"
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file not found at {model_path}")

model = tf.keras.models.load_model(model_path)

# Load class labels

labels_file_path = "Model/class_indices.csv"
if not os.path.exists(labels_file_path):
    raise FileNotFoundError(f"Labels file not found at {labels_file_path}")

with open(labels_file_path, 'r') as f:
    next(f)  # Skip header
    class_labels = [line.strip().split(",")[0] for line in f]

# ----------------------------
# MediaPipe hand detector
# ----------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

# ----------------------------
# Parameters
# ----------------------------
img_size = (88, 88)
hand_size = 300

# ----------------------------
# Initialize webcam robustly
# ----------------------------
def init_camera():
    system = platform.system()
    cap = None
    if system == "Darwin":
        # macOS: Try AVFoundation first (works on M1/M2)
        cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    elif system == "Windows":
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    else:
        # Linux or others
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Warning: Could not open webcam. Falling back to test image.")
        return None
    return cap

cap = init_camera()

# ----------------------------
# Helper function: predict hand gesture
# ----------------------------
def predict_hand(img):
    gray_crop = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized_crop = cv2.resize(gray_crop, img_size)
    normalized_crop = resized_crop / 255.0
    reshaped_crop = np.reshape(normalized_crop, (1, img_size[0], img_size[1], 1))
    predictions = model.predict(reshaped_crop, verbose=0)
    idx = np.argmax(predictions[0])
    label = class_labels[idx]
    confidence = predictions[0][idx]
    return label, confidence

# ----------------------------
# Main loop
# ----------------------------
while True:
    if cap:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame from webcam.")
            break
        frame = cv2.flip(frame, 1)
    else:
        test_img_path = "test_hand.jpg"
        if not os.path.exists(test_img_path):
            print(f"No webcam and test image not found at {test_img_path}. Exiting.")
            break
        frame = cv2.imread(test_img_path)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            h, w, _ = frame.shape
            xs = [int(lm.x * w) for lm in hand_landmarks.landmark]
            ys = [int(lm.y * h) for lm in hand_landmarks.landmark]

            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            cx, cy = (min_x + max_x) // 2, (min_y + max_y) // 2
            size = max(max_x - min_x, max_y - min_y) + 100
            min_x = max(cx - size // 2, 0)
            min_y = max(cy - size // 2, 0)
            max_x = min(cx + size // 2, w)
            max_y = min(cy + size // 2, h)

            hand_img = frame[min_y:max_y, min_x:max_x]
            hand_img = cv2.resize(hand_img, (hand_size, hand_size))

            label, confidence = predict_hand(hand_img)

            cv2.rectangle(frame, (min_x, min_y), (max_x, max_y), (255, 0, 255), 2)
            cv2.putText(frame, f"{label} ({confidence*100:.1f}%)",
                        (min_x, min_y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (255, 0, 0), 2, cv2.LINE_AA)

    cv2.imshow("ASL Hand Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

if cap:
    cap.release()
cv2.destroyAllWindows()
