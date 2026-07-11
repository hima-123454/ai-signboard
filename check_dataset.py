import os
import numpy as np

DATA_PATH = "word_sequence_dataset"

total_words = 0
total_sequences = 0

for word in sorted(os.listdir(DATA_PATH)):

    folder = os.path.join(DATA_PATH, word)

    if not os.path.isdir(folder):
        continue

    files = [f for f in os.listdir(folder) if f.endswith(".npy")]

    print(f"{word:20s} : {len(files)} sequences")

    total_words += 1
    total_sequences += len(files)

print("\n----------------------")
print("Total Words :", total_words)
print("Total Sequences :", total_sequences)