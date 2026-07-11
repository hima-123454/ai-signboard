import cv2
import mediapipe as mp
import joblib
import numpy as np

# Load trained model
model = joblib.load("model/sign_model.pkl")

# Initialize MediaPipe
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

camera = cv2.VideoCapture(0)

# --------------------------
# Subtitle variables
# --------------------------
subtitle = ""

previous_prediction = ""

stable_count = 0

STABLE_FRAMES = 10

sign_added = False

while True:

    success, frame = camera.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    prediction = ""

    if results.multi_hand_landmarks:

        landmarks = []

        # Draw hands and collect landmarks
        for hand in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            for point in hand.landmark:
                landmarks.extend([
                    point.x,
                    point.y,
                    point.z
                ])

        # Pad with zeros if only one hand is detected
        while len(landmarks) < 126:
            landmarks.append(0)

        # Predict only if exactly 126 values
        if len(landmarks) == 126:

            prediction = model.predict(
                np.array([landmarks])
            )[0]

            cv2.putText(
                frame,
                "Prediction: " + prediction,
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            # --------------------------
            # Stable prediction logic
            # --------------------------

            if prediction == previous_prediction:

                stable_count += 1

            else:

                previous_prediction = prediction
                stable_count = 0
                sign_added = False

            # Add only once
            if stable_count >= STABLE_FRAMES and not sign_added:

                subtitle += prediction

                sign_added = True

                print("Subtitle:", subtitle)

    else:

        previous_prediction = ""
        stable_count = 0
        sign_added = False

    # --------------------------
    # Subtitle Bar
    # --------------------------

    cv2.rectangle(
        frame,
        (0, 430),
        (640, 480),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        frame,
        "Subtitle: " + subtitle,
        (10, 465),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.imshow("AI SignBridge", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    if key == ord('c'):
        subtitle = ""

camera.release()
cv2.destroyAllWindows()