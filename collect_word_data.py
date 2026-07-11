import os
import cv2
import mediapipe as mp
import numpy as np
import time

# ===============================
# CHANGE THIS WORD EACH TIME
# ===============================
WORD = "HELLO"

# Number of samples to collect
TOTAL_SAMPLES = 30

# Folder
DATA_PATH = "word_sequence_dataset"

# ===============================
# Create Folder
# ===============================
word_path = os.path.join(DATA_PATH, WORD)

os.makedirs(word_path, exist_ok=True)

existing = len([f for f in os.listdir(word_path) if f.endswith(".npy")])

print(f"Existing Samples : {existing}")

# ===============================
# MediaPipe
# ===============================
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

draw = mp.solutions.drawing_utils

# ===============================
# Webcam
# ===============================
cap = cv2.VideoCapture(0)

# ===============================
# Landmark Function
# ===============================
def extract(results):

    data=[]

    if results.multi_hand_landmarks:

        for hand in results.multi_hand_landmarks:

            for lm in hand.landmark:
                data.extend([lm.x,lm.y,lm.z])

        if len(results.multi_hand_landmarks)==1:
            data.extend([0]*63)

    else:
        data=[0]*126

    return np.array(data)

# ===============================
# Collect Data
# ===============================
sample_no = existing

while sample_no < existing + TOTAL_SAMPLES:

    print(f"\nPrepare for Sample {sample_no}")

    countdown = 3

    while countdown>0:

        ret,frame=cap.read()

        frame=cv2.flip(frame,1)

        cv2.putText(
            frame,
            f"{WORD}",
            (30,60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0,255,0),
            3
        )

        cv2.putText(
            frame,
            f"Starting in {countdown}",
            (30,120),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,0,255),
            2
        )

        cv2.imshow("Collector",frame)

        cv2.waitKey(1)

        time.sleep(1)

        countdown-=1

    sequence=[]

    while len(sequence)<30:

        ret,frame=cap.read()

        frame=cv2.flip(frame,1)

        rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)

        results=hands.process(rgb)

        if results.multi_hand_landmarks:

            for hand in results.multi_hand_landmarks:

                draw.draw_landmarks(
                    frame,
                    hand,
                    mp_hands.HAND_CONNECTIONS
                )

        keypoints=extract(results)

        sequence.append(keypoints)

        cv2.putText(
            frame,
            f"Recording {len(sequence)}/30",
            (20,40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255,0,0),
            2
        )

        cv2.imshow("Collector",frame)

        if cv2.waitKey(1)==27:
            cap.release()
            cv2.destroyAllWindows()
            exit()

    np.save(
        os.path.join(word_path,f"{sample_no}.npy"),
        np.array(sequence)
    )

    print(f"Saved Sample {sample_no}")

    sample_no+=1

cap.release()
cv2.destroyAllWindows()

print("\nCollection Completed!")