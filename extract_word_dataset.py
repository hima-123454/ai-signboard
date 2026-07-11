import os
import cv2
import numpy as np
import mediapipe as mp
from tqdm import tqdm

# ===========================================
# SETTINGS
# ===========================================

DATASET_PATH = r"dataset\ISL_CSLRT_Corpus\ISL_CSLRT_Corpus\Frames_Word_Level"
OUTPUT_PATH = "word_sequence_dataset"

SEQUENCE_LENGTH = 30
WINDOW_STEP = 1

os.makedirs(OUTPUT_PATH, exist_ok=True)

# ===========================================
# MEDIAPIPE
# ===========================================

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.5
)

# ===========================================
# LANDMARK EXTRACTION
# ===========================================

def extract_landmarks(image):

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    landmarks = np.zeros(126, dtype=np.float32)

    if results.multi_hand_landmarks:

        for hand_index, hand in enumerate(results.multi_hand_landmarks[:2]):

            start = hand_index * 63

            for i, lm in enumerate(hand.landmark):

                landmarks[start + i * 3] = lm.x
                landmarks[start + i * 3 + 1] = lm.y
                landmarks[start + i * 3 + 2] = lm.z

    return landmarks

# ===========================================
# START
# ===========================================

print("=" * 60)
print("Creating Word Dataset")
print("=" * 60)

total_samples = 0

word_folders = sorted(os.listdir(DATASET_PATH))

for word in word_folders:

    folder = os.path.join(DATASET_PATH, word)

    if not os.path.isdir(folder):
        continue

    print(f"\nProcessing: {word}")

    images = sorted([
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    frames = []

    for img_name in tqdm(images, leave=False):

        img_path = os.path.join(folder, img_name)

        img = cv2.imread(img_path)

        if img is None:
            continue

        frames.append(extract_landmarks(img))

    if len(frames) == 0:
        print("No valid frames.")
        continue

    # ---------------------------------------
    # Pad to 30 frames
    # ---------------------------------------

    while len(frames) < SEQUENCE_LENGTH:
        frames.append(frames[-1].copy())

    word_output = os.path.join(OUTPUT_PATH, word)
    os.makedirs(word_output, exist_ok=True)

    sample_id = 0

    # ---------------------------------------
    # Sliding Window Samples
    # ---------------------------------------

    if len(frames) == SEQUENCE_LENGTH:

        np.save(
            os.path.join(word_output, f"{sample_id}.npy"),
            np.array(frames)
        )

        sample_id += 1

    else:

        for start in range(0,
                           len(frames) - SEQUENCE_LENGTH + 1,
                           WINDOW_STEP):

            sequence = frames[start:start + SEQUENCE_LENGTH]

            np.save(
                os.path.join(word_output,
                             f"{sample_id}.npy"),
                np.array(sequence)
            )

            sample_id += 1

    # ---------------------------------------
    # Extra augmented samples
    # ---------------------------------------

    reverse_frames = frames[::-1]

    if len(reverse_frames) >= SEQUENCE_LENGTH:

        np.save(
            os.path.join(word_output,
                         f"{sample_id}.npy"),
            np.array(reverse_frames[:SEQUENCE_LENGTH])
        )

        sample_id += 1

    print(f"Created {sample_id} samples")

    total_samples += sample_id

hands.close()

print("\n" + "=" * 60)
print("Dataset Creation Complete!")
print("=" * 60)
print("Total Words :", len(word_folders))
print("Total Samples :", total_samples)
print("=" * 60)