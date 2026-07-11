import cv2
import mediapipe as mp
import os
import csv

# Dataset path
dataset_path = "dataset/ISL_CSLRT_Corpus/ISL_CSLRT_Corpus/Frames_Word_Level"

# Output CSV
output_csv = "landmarks_dataset.csv"

mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=2,
    min_detection_confidence=0.5
)

# Create CSV header
header = ["label"]

for hand in range(2):
    for i in range(21):
        header.extend([
            f"h{hand+1}_x{i}",
            f"h{hand+1}_y{i}",
            f"h{hand+1}_z{i}"
        ])

with open(output_csv, "w", newline="") as file:

    writer = csv.writer(file)
    writer.writerow(header)

    total = 0

    classes = sorted(os.listdir(dataset_path))

    for label in classes:

        class_path = os.path.join(dataset_path, label)

        if not os.path.isdir(class_path):
            continue

        print("Processing:", label)

        for image_name in os.listdir(class_path):

            image_path = os.path.join(class_path, image_name)

            image = cv2.imread(image_path)

            if image is None:
                continue

            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            results = hands.process(rgb)

            if not results.multi_hand_landmarks:
                continue

            row = [label]

            hand_count = 0

            for hand_landmarks in results.multi_hand_landmarks:

                for lm in hand_landmarks.landmark:
                    row.extend([lm.x, lm.y, lm.z])

                hand_count += 1

                if hand_count == 2:
                    break

            while hand_count < 2:
                row.extend([0] * 63)
                hand_count += 1

            writer.writerow(row)
            total += 1

print("\nFinished!")
print("Samples saved:", total)
print("CSV:", output_csv)