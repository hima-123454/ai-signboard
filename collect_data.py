import cv2
import mediapipe as mp
import csv
import os

# -----------------------------
# Change this label for each sign
# Example: A, B, HELLO, THANKYOU
# -----------------------------
label = "E"

# Create dataset folder
folder = os.path.join("dataset", label)
os.makedirs(folder, exist_ok=True)

# MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# Webcam
camera = cv2.VideoCapture(0)

count = len(os.listdir(folder))

print("===================================")
print("Press 'S' to save a sample")
print("Press 'Q' to quit")
print("===================================")

while True:

    success, frame = camera.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    all_landmarks = []

    if results.multi_hand_landmarks:

        # Draw all detected hands
        for hand in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            for point in hand.landmark:
                all_landmarks.extend([point.x, point.y, point.z])

    # If only one hand is detected, pad the second hand with zeros
    if len(all_landmarks) == 63:
        all_landmarks.extend([0.0] * 63)

    # Display sample count
    cv2.putText(
        frame,
        f"Samples: {count}",
        (10, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        "Press S to Save | Q to Quit",
        (10, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 0, 0),
        2
    )

    cv2.imshow("Collect Sign Data", frame)

    # Read keyboard only once
    key = cv2.waitKey(1) & 0xFF

    # Save sample
    if key == ord('s'):

        if len(all_landmarks) > 0:

            file = os.path.join(folder, f"{count}.csv")

            with open(file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(all_landmarks + [label])

            print(f"Saved: {file}")

            count += 1

        else:
            print("No hand detected!")

    # Quit
    elif key == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()