import os
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# ======================================
# Load Dataset
# ======================================

DATASET_PATH = "word_sequence_dataset"

X = []
y = []

print("=" * 60)
print("Loading Dataset...")
print("=" * 60)

for label in sorted(os.listdir(DATASET_PATH)):

    label_path = os.path.join(DATASET_PATH, label)

    if not os.path.isdir(label_path):
        continue

    for file in os.listdir(label_path):

        if file.endswith(".npy"):

            sample = np.load(os.path.join(label_path, file))

            X.append(sample)
            y.append(label)

X = np.array(X, dtype=np.float32)

encoder = LabelEncoder()
y = encoder.fit_transform(y)

labels = encoder.classes_

print("Samples :", len(X))
print("Classes :", len(labels))
print("Input Shape :", X.shape)

# ======================================
# Save labels
# ======================================

np.save("word_labels.npy", labels)

# ======================================
# Train/Test Split
# ======================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.35,
    random_state=42,
    stratify=y
)

# ======================================
# Build Model
# ======================================

model = Sequential()

model.add(LSTM(
    128,
    return_sequences=True,
    input_shape=(30,126)
))

model.add(Dropout(0.3))

model.add(LSTM(64))

model.add(Dropout(0.3))

model.add(Dense(128, activation="relu"))

model.add(Dense(len(labels), activation="softmax"))

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ======================================
# Callbacks
# ======================================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=8,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "word_model.keras",
    save_best_only=True
)

# ======================================
# Train
# ======================================

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=50,
    batch_size=8,
    callbacks=[early_stop, checkpoint]
)

# ======================================
# Evaluate
# ======================================

loss, accuracy = model.evaluate(X_test, y_test)

print("\n")
print("=" * 60)
print("Training Completed")
print("=" * 60)
print("Accuracy :", accuracy)

model.save("word_model.keras")

print("Model Saved -> word_model.keras")
print("Labels Saved -> word_labels.npy")