import cv2
import mediapipe as mp
import numpy as np
from collections import deque
from tensorflow.keras.models import load_model

# ==========================================
# Load Model
# ==========================================
print("Loading model...")

model = load_model("word_model.keras")
labels = np.load("word_labels.npy", allow_pickle=True)

print("Model loaded successfully!")
print("Total Words:", len(labels))

# ==========================================
# MediaPipe Hands
# ==========================================
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

mp_draw = mp.solutions.drawing_utils

# ==========================================
# Webcam
# ==========================================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Cannot open webcam!")
    exit()

# ==========================================
# Sequence Storage
# ==========================================
sequence = deque(maxlen=30)

predicted_word = "Waiting..."
confidence = 0.0

# ==========================================
# Landmark Extraction
# ==========================================
def extract_keypoints(results):

    keypoints = []

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            for lm in hand_landmarks.landmark:
                keypoints.extend([lm.x, lm.y, lm.z])

        # If only one hand detected, pad second hand
        if len(results.multi_hand_landmarks) == 1:
            keypoints.extend([0] * 63)

    else:
        keypoints = [0] * 126

    return np.array(keypoints, dtype=np.float32)


print("\nStarting Prediction...")
print("Press ESC to quit.\n")

# ==========================================
# Main Loop
# ==========================================
while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to read webcam.")
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    # Draw landmarks
    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    # Extract features
    keypoints = extract_keypoints(results)

    sequence.append(keypoints)

    # Predict after 30 frames
    if len(sequence) == 30:

        input_data = np.expand_dims(np.array(sequence), axis=0)

        prediction = model.predict(input_data, verbose=0)[0]

        index = np.argmax(prediction)

        confidence = float(prediction[index])

        # Show prediction always
        if confidence >= 0.70:
            predicted_word = labels[index]
        else:
            predicted_word = "Maybe: " + str(labels[index])

    # ======================================
    # Display
    # ======================================

    cv2.rectangle(frame, (0, 0), (640, 80), (0, 0, 0), -1)

    cv2.putText(
        frame,
        "Prediction:",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        str(predicted_word),
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Confidence: {confidence:.2f}",
        (360, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    cv2.imshow("AI SignBridge - Word Recognition", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == 27:   # ESC
        break

# ==========================================
# Cleanup
# ==========================================
cap.release()
cv2.destroyAllWindows()