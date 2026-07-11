import cv2
import numpy as np
import pickle
import mediapipe as mp
import pyttsx3
import ollama

from tensorflow.keras.models import load_model

# =====================================
# Load AI Model
# =====================================

print("Loading AI Model...")

model = load_model("landmark_model_v2.h5")

labels = pickle.load(open("landmark_labels.pkl", "rb"))

print("Model Loaded Successfully!")

# =====================================
# Text To Speech
# =====================================

engine = pyttsx3.init()

engine.setProperty("rate", 160)
engine.setProperty("volume", 1.0)


def speak(text):
    engine.say(text)
    engine.runAndWait()


# =====================================
# Ollama Grammar Correction
# =====================================

def improve_sentence(sentence):

    try:

        response = ollama.chat(

            model="llama3",

            messages=[

                {
                    "role": "system",
                    "content":
                    "Convert the given sign language words into one natural English sentence. Return only the corrected sentence."
                },

                {
                    "role": "user",
                    "content": sentence
                }

            ]

        )

        return response["message"]["content"].strip()

    except Exception as e:

        print("Ollama Error:", e)

        return sentence


# =====================================
# MediaPipe Hands
# =====================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(

    static_image_mode=False,

    max_num_hands=2,

    min_detection_confidence=0.5,

    min_tracking_confidence=0.5

)

# =====================================
# Webcam
# =====================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("Cannot open webcam")

    exit()

# =====================================
# Variables
# =====================================

sentence = []

display_sentence = ""

last_prediction = ""

stable_word = ""

stable_count = 0

confidence = 0.0

CONFIDENCE_THRESHOLD = 0.80

STABLE_FRAMES = 12
# =====================================
# Main Loop
# =====================================

while True:

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    landmarks = []

    if results.multi_hand_landmarks:

        # Collect landmarks from both hands
        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

        # Pad if only one hand detected
        while len(landmarks) < 126:
            landmarks.extend([0, 0, 0])

        landmarks = landmarks[:126]

        sample = np.array(landmarks).reshape(1, 126)

        prediction = model.predict(sample, verbose=0)

        index = np.argmax(prediction)

        confidence = float(prediction[0][index])

        word = labels.inverse_transform([index])[0]

        # -----------------------------
        # Stable Prediction
        # -----------------------------

        if confidence >= CONFIDENCE_THRESHOLD:

            if word == stable_word:
                stable_count += 1
            else:
                stable_word = word
                stable_count = 1

            if stable_count >= STABLE_FRAMES:

                last_prediction = stable_word

        else:

            stable_word = ""
            stable_count = 0

        # -----------------------------
        # Display Prediction
        # -----------------------------

        cv2.putText(
            frame,
            f"Prediction : {last_prediction}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Confidence : {confidence:.2f}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

    else:

        stable_word = ""
        stable_count = 0

        cv2.putText(
            frame,
            "No Hands Detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    # -----------------------------
    # Display Sentence
    # -----------------------------

    cv2.putText(
        frame,
        "Sentence:",
        (20, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        display_sentence,
        (20, 185),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.imshow("AI SignBridge", frame)

    key = cv2.waitKey(1) & 0xFF

    # =====================================
    # SPACE -> Add Word
    # =====================================

    if key == ord(" "):

        if last_prediction != "":

            if len(sentence) == 0 or sentence[-1] != last_prediction:

                sentence.append(last_prediction)

                display_sentence = " ".join(sentence)

                print("Sentence:", display_sentence)

    # =====================================
    # ENTER -> AI Grammar
    # =====================================

    elif key == 13:

        if len(sentence) > 0:

            raw = " ".join(sentence)

            print("\nOriginal:", raw)

            ai = improve_sentence(raw)

            print("AI:", ai)

            display_sentence = ai

    # =====================================
    # S -> Speak
    # =====================================

    elif key == ord("s"):

        if display_sentence != "":

            print("Speaking...")

            speak(display_sentence)

    # =====================================
    # B -> Remove Last Word
    # =====================================

    elif key == ord("b"):

        if len(sentence) > 0:

            sentence.pop()

            display_sentence = " ".join(sentence)

    # =====================================
    # C -> Clear
    # =====================================

    elif key == ord("c"):

        sentence.clear()

        display_sentence = ""

        last_prediction = ""

        stable_word = ""

        stable_count = 0

        print("Sentence Cleared")

    # =====================================
    # ESC -> Exit
    # =====================================

    elif key == 27:

        break

# =====================================
# Cleanup
# =====================================

cap.release()

cv2.destroyAllWindows()