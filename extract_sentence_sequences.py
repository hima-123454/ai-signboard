import os
import cv2
import numpy as np
import mediapipe as mp

# ==========================================
# Dataset Paths
# ==========================================

INPUT_DIR = r"dataset\ISL_CSLRT_Corpus\ISL_CSLRT_Corpus\Frames_Word_Level"
OUTPUT_DIR = "landmark_dataset"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# MediaPipe Setup
# ==========================================

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,
    min_detection_confidence=0.5
)

# ==========================================
# Landmark Extraction Function
# ==========================================

def extract_landmarks(results):

    landmarks = []

    if results.multi_hand_landmarks:

        for hand in results.multi_hand_landmarks:

            for lm in hand.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

        # Pad if only one hand is detected
        if len(results.multi_hand_landmarks) == 1:
            landmarks.extend([0] * 63)

    else:
        landmarks = [0] * 126

    return np.array(landmarks, dtype=np.float32)

# ==========================================
# Statistics
# ==========================================

total_words = 0
total_images = 0
saved_files = 0
failed_images = 0

# ==========================================
# Process Every Word Folder
# ==========================================

word_folders = sorted(os.listdir(INPUT_DIR))

for word in word_folders:

    word_path = os.path.join(INPUT_DIR, word)

    if not os.path.isdir(word_path):
        continue

    total_words += 1

    print(f"\nProcessing: {word}")

    output_word = os.path.join(OUTPUT_DIR, word)
    os.makedirs(output_word, exist_ok=True)

    image_files = sorted(os.listdir(word_path))

    index = 0

    for image_name in image_files:

        if not image_name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        image_path = os.path.join(word_path, image_name)

        image = cv2.imread(image_path)

        if image is None:
            failed_images += 1
            continue

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb)

        landmarks = extract_landmarks(results)

        save_path = os.path.join(output_word, f"{index}.npy")

        np.save(save_path, landmarks)

        index += 1
        total_images += 1
        saved_files += 1

    print(f"Saved {index} landmarks.")

hands.close()

print("\n==========================")
print("Extraction Finished")
print("==========================")
print("Words Processed :", total_words)
print("Images Processed:", total_images)
print("Landmarks Saved :", saved_files)
print("Failed Images   :", failed_images)
print("==========================")