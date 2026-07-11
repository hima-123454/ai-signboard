import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from collections import deque

# -----------------------------
# Load Model
# -----------------------------
model = tf.keras.models.load_model("sentence_model.keras")

# -----------------------------
# Load Labels
# -----------------------------
labels = np.load("sentence_labels.npy", allow_pickle=True)

print("===================================")
print("Model Loaded Successfully!")
print("Total Sentences:", len(labels))
print("===================================")

# -----------------------------
# MediaPipe Hands
# -----------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# -----------------------------
# Webcam
# -----------------------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open webcam!")
    exit()

# -----------------------------
# Sequence Buffer
# -----------------------------
SEQUENCE_LENGTH = 30
sequence = deque(maxlen=SEQUENCE_LENGTH)

print("Camera Started...")
print("Press Q or ESC to Exit")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # Mirror image
    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    # ---------------------------------------
    # Create fixed-size landmark vector
    # ---------------------------------------
    landmarks = np.zeros(126, dtype=np.float32)

    if results.multi_hand_landmarks:

        for hand_index, hand_landmarks in enumerate(results.multi_hand_landmarks[:2]):

            # Draw landmarks
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            start = hand_index * 63

            for i, lm in enumerate(hand_landmarks.landmark):

                landmarks[start + i * 3] = lm.x
                landmarks[start + i * 3 + 1] = lm.y
                landmarks[start + i * 3 + 2] = lm.z

    # ---------------------------------------
    # Store latest frame
    # ---------------------------------------
    sequence.append(landmarks)

    prediction = "Waiting..."
    confidence = 0.0

    # ---------------------------------------
    # Predict after 30 frames
    # ---------------------------------------
    if len(sequence) == SEQUENCE_LENGTH:

        input_data = np.expand_dims(np.array(sequence), axis=0)

        pred = model.predict(input_data, verbose=0)[0]

        confidence = float(np.max(pred))

        prediction = labels[np.argmax(pred)]

    # ---------------------------------------
    # Display Information
    # ---------------------------------------
    cv2.putText(
        frame,
        f"Frames: {len(sequence)}/{SEQUENCE_LENGTH}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Prediction: {prediction}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 0, 0),
        2
    )

    cv2.putText(
        frame,
        f"Confidence: {confidence:.2f}",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )

    cv2.putText(
        frame,
        "Press Q or ESC to Exit",
        (20, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow("AI SignBridge - Sentence Recognition", frame)

    # ---------------------------------------
    # Exit
    # ---------------------------------------
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q') or key == 27:
        break

# -----------------------------
# Cleanup
# -----------------------------
cap.release()
cv2.destroyAllWindows()
hands.close()

print("Application Closed.")