import cv2
import mediapipe as mp
import numpy as np
import joblib

# Load trained model
model = joblib.load("model/sign_model.pkl")

# MediaPipe setup
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

camera = cv2.VideoCapture(0)

while True:

    success, frame = camera.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    prediction = "No Hand"

    # Always create 126 features (2 hands × 21 landmarks × 3 values)
    landmarks = [0.0] * 126

    if results.multi_hand_landmarks:

        for i, hand in enumerate(results.multi_hand_landmarks):

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            if i >= 2:
                break

            offset = i * 63

            for j, point in enumerate(hand.landmark):

                landmarks[offset + j * 3] = point.x
                landmarks[offset + j * 3 + 1] = point.y
                landmarks[offset + j * 3 + 2] = point.z

        data = np.array(landmarks).reshape(1, -1)

        prediction = model.predict(data)[0]

    cv2.putText(
        frame,
        "Prediction: " + prediction,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("AI SignBridge", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()