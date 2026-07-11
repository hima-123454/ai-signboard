import os
import shutil

SOURCE = "landmark_dataset"
DESTINATION = "selected_dataset"

WORDS = [
    "HELLO",
    "THANK",
    "PLEASE",
    "HELP",
    "YES",
    "NO",
    "GOOD",
    "BAD",
    "WATER",
    "FOOD",
    "SORRY",
    "NAME",
    "YOU",
    "COME",
    "GO",
    "STOP",
    "WHAT",
    "WHERE",
    "WHO",
    "HOW"
]

os.makedirs(DESTINATION, exist_ok=True)

copied = 0

for word in WORDS:

    src = os.path.join(SOURCE, word)
    dst = os.path.join(DESTINATION, word)

    if os.path.exists(src):
        shutil.copytree(src, dst, dirs_exist_ok=True)
        copied += 1
        print(f"Copied: {word}")
    else:
        print(f"Missing: {word}")

print()
print("Done!")
print("Folders copied:", copied)