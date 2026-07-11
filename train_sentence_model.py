import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

# ==========================
# Dataset Path
# ==========================
DATASET = "sequence_dataset"

X = []
y = []
labels = []

# ==========================
# Load Dataset
# ==========================
for i, sentence in enumerate(sorted(os.listdir(DATASET))):

    sentence_path = os.path.join(DATASET, sentence)

    if not os.path.isdir(sentence_path):
        continue

    labels.append(sentence)

    for file in os.listdir(sentence_path):

        if file.endswith(".npy"):

            file_path = os.path.join(sentence_path, file)

            data = np.load(file_path)

            if data.shape == (30, 126):

                X.append(data)
                y.append(i)

X = np.array(X, dtype=np.float32)
y = np.array(y)

print("Samples:", len(X))
print("Classes:", len(labels))
print("Input Shape:", X.shape)

# ==========================
# Train/Test Split
# ==========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    shuffle=True
)

# ==========================
# One-Hot Encoding
# ==========================
y_train = to_categorical(y_train, num_classes=len(labels))
y_test = to_categorical(y_test, num_classes=len(labels))

# ==========================
# Build Model
# ==========================
model = Sequential([

    Input(shape=(30, 126)),

    LSTM(
        128,
        return_sequences=True
    ),

    Dropout(0.3),

    LSTM(64),

    Dropout(0.3),

    Dense(
        128,
        activation="relu"
    ),

    Dense(
        len(labels),
        activation="softmax"
    )

])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==========================
# Early Stopping
# ==========================
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

# ==========================
# Train
# ==========================
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=50,
    batch_size=8,
    callbacks=[early_stop]
)

# ==========================
# Evaluate
# ==========================
loss, accuracy = model.evaluate(
    X_test,
    y_test
)

print("\nFinal Accuracy:", accuracy)

# ==========================
# Save Model
# ==========================
model.save("sentence_model.keras")
np.save("sentence_labels.npy", np.array(labels))

print("\n==========================")
print("Training Completed!")
print("==========================")
print("Model saved as sentence_model.keras")
print("Labels saved as sentence_labels.npy")