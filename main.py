import cv2
import numpy as np
import pickle
import mediapipe as mp
import pyttsx3
import ollama

from tensorflow.keras.models import load_model


# ==========================================
# LOAD TRAINED SIGN LANGUAGE MODEL
# ==========================================

print("Loading AI SignBridge Model...")

model = load_model("landmark_model_v2.h5")

with open("landmark_labels.pkl", "rb") as f:
    labels = pickle.load(f)

print("Model Loaded Successfully!")


# ==========================================
# TEXT TO SPEECH
# ==========================================

engine = pyttsx3.init()

engine.setProperty("rate", 160)
engine.setProperty("volume", 1.0)


def speak(text):

    engine.say(text)
    engine.runAndWait()



# ==========================================
# OLLAMA GRAMMAR CORRECTION
# ==========================================

def improve_sentence(sentence):

    try:

        response = ollama.chat(

            model="llama3",

            messages=[

                {
                    "role": "system",
                    "content":
                    "Convert sign language words into a proper English sentence. Return only the corrected sentence."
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
    # ==========================================
# MEDIAPIPE HAND DETECTION
# ==========================================

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


hands = mp_hands.Hands(

    static_image_mode=False,

    max_num_hands=2,

    min_detection_confidence=0.5,

    min_tracking_confidence=0.5

)


# ==========================================
# OPEN WEBCAM
# ==========================================

camera = cv2.VideoCapture(0)


if not camera.isOpened():

    print("Camera not detected!")

    exit()


print("Camera Started Successfully!")



# ==========================================
# VARIABLES
# ==========================================


sentence = []

display_sentence = ""


# Current predicted word

current_word = ""


# Stable prediction variables

stable_word = ""

stable_count = 0


# Last added word (avoid duplicates)

last_added_word = ""


confidence = 0.0



# Settings

CONFIDENCE_THRESHOLD = 0.80

STABLE_FRAMES = 15
# ==========================================
# MAIN LOOP
# ==========================================

while True:

    success, frame = camera.read()

    if not success:
        print("Frame capture failed!")
        break


    # Mirror camera
    frame = cv2.flip(frame, 1)


    # Convert BGR to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


    # Detect hands
    results = hands.process(rgb)


    landmarks = []


    # ==========================================
    # HAND LANDMARK EXTRACTION
    # ==========================================

    if results.multi_hand_landmarks:


        for hand_landmarks in results.multi_hand_landmarks:


            # Draw hand skeleton

            mp_draw.draw_landmarks(

                frame,

                hand_landmarks,

                mp_hands.HAND_CONNECTIONS

            )


            # Extract 21 landmarks

            for lm in hand_landmarks.landmark:

                landmarks.extend([

                    lm.x,

                    lm.y,

                    lm.z

                ])



        # If only one hand detected
        # add zeros for second hand

        while len(landmarks) < 126:

            landmarks.extend([0,0,0])


        # Keep exactly 126 values

        landmarks = landmarks[:126]



        # Convert for model

        sample = np.array(landmarks).reshape(1,126)



        # ==========================================
        # MODEL PREDICTION
        # ==========================================


        prediction = model.predict(

            sample,

            verbose=0

        )


        index = np.argmax(prediction)


        confidence = float(

            prediction[0][index]

        )


        current_word = labels.inverse_transform(

            [index]

        )[0]



        # ==========================================
        # STABLE WORD DETECTION
        # ==========================================


        if confidence >= CONFIDENCE_THRESHOLD:


            if current_word == stable_word:


                stable_count += 1


            else:


                stable_word = current_word

                stable_count = 1



        else:


            stable_word = ""

            stable_count = 0




        # ==========================================
        # AUTO ADD WORD
        # ==========================================


        if stable_count >= STABLE_FRAMES:


            if stable_word != last_added_word:


                sentence.append(stable_word)


                display_sentence = " ".join(sentence)


                print(

                    "Sentence:",

                    display_sentence

                )


                last_added_word = stable_word


            stable_count = 0




    else:


        current_word = ""

        confidence = 0.0



    # ==========================================
    # DISPLAY INFORMATION
    # ==========================================


    cv2.putText(

        frame,

        f"Word: {current_word}",

        (20,40),

        cv2.FONT_HERSHEY_SIMPLEX,

        1,

        (0,255,0),

        2

    )


    cv2.putText(

        frame,

        f"Confidence: {confidence:.2f}",

        (20,80),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.8,

        (255,255,0),

        2

    )


    cv2.putText(

        frame,

        "Sentence:",

        (20,130),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.8,

        (255,255,255),

        2

    )


    cv2.putText(

        frame,

        display_sentence,

        (20,170),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.8,

        (255,255,255),

        2

    )



    cv2.imshow(

        "AI SignBridge",

        frame

    )


    key = cv2.waitKey(1) & 0xFF
        # ==========================================
    # KEY CONTROLS
    # ==========================================


    # Press ENTER -> AI Grammar Correction
    if key == 13:


        if len(sentence) > 0:


            raw_sentence = " ".join(sentence)


            print("\nOriginal Sentence:")

            print(raw_sentence)



            try:

                response = ollama.chat(

                    model="llama3",

                    messages=[

                        {

                            "role":"system",

                            "content":
                            "Convert sign language words into a grammatically correct English sentence. Return only the corrected sentence."

                        },

                        {

                            "role":"user",

                            "content":raw_sentence

                        }

                    ]

                )


                corrected_sentence = response["message"]["content"].strip()



                display_sentence = corrected_sentence



                print("AI Corrected:")

                print(corrected_sentence)



            except Exception as e:


                print("Ollama Error:", e)




    # Press S -> Speak sentence
    elif key == ord('s'):


        if display_sentence != "":


            print("Speaking:", display_sentence)


            engine.say(display_sentence)

            engine.runAndWait()




    # Press C -> Clear sentence
    elif key == ord('c'):


        sentence.clear()


        display_sentence = ""


        last_added_word = ""


        stable_word = ""


        stable_count = 0


        print("Sentence cleared")




    # Press ESC -> Exit
    elif key == 27:


        break



# ==========================================
# RELEASE RESOURCES
# ==========================================


camera.release()


cv2.destroyAllWindows()