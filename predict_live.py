import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import os


# Load model
model = tf.keras.models.load_model("sign_model.h5")


# Labels
dataset_path = "dataset/ISL_CSLRT_Corpus/ISL_CSLRT_Corpus/Frames_Word_Level"

classes = os.listdir(dataset_path)


IMG_SIZE = 128


# MediaPipe setup
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.4,
    min_tracking_confidence=0.4
)

mp_draw = mp.solutions.drawing_utils


# Camera
cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)



while True:

    ret, frame = cap.read()

    if not ret:
        break


    # Mirror camera
    frame = cv2.flip(frame, 1)


    # Convert BGR to RGB
    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # Detect hands
    results = hands.process(rgb)


    word = "No hand detected"


    if results.multi_hand_landmarks:

     h, w, _ = frame.shape

    all_x = []
    all_y = []

    # Draw landmarks and collect points
    for hand_landmarks in results.multi_hand_landmarks:

        mp_draw.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

        for lm in hand_landmarks.landmark:

            all_x.append(int(lm.x * w))
            all_y.append(int(lm.y * h))

    # One bounding box for all hands
    x_min = max(min(all_x) - 50, 0)
    y_min = max(min(all_y) - 50, 0)

    x_max = min(max(all_x) + 50, w)
    y_max = min(max(all_y) + 50, h)

    cv2.rectangle(
        frame,
        (x_min, y_min),
        (x_max, y_max),
        (0,255,0),
        2
    )

    hand_img = frame[y_min:y_max, x_min:x_max]

    if hand_img.size != 0:

        img = cv2.resize(hand_img, (IMG_SIZE, IMG_SIZE))

        img = img.astype(np.float32) / 255.0

        img = np.expand_dims(img, axis=0)

        prediction = model.predict(img, verbose=0)

        confidence = np.max(prediction)

        if confidence > 0.70:
            word = classes[np.argmax(prediction)]
        else:
            word = "Low confidence"


    # Display word
    cv2.putText(
        frame,
        word,
        (20,50),
        cv2.FONT_HERSHEY_SIMPLEX,
        2,
        (0,255,0),
        3
    )


    cv2.imshow(
        "AI SignBridge",
        frame
    )


    # Press q to exit
    if cv2.waitKey(5) & 0xFF == ord("q"):
        break



cap.release()
cv2.destroyAllWindows()