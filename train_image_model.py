import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping

print("Loading dataset...")

# -----------------------------
# Load CSV
# -----------------------------

df = pd.read_csv("landmarks_dataset.csv")

print(df.shape)

# -----------------------------
# Features and Labels
# -----------------------------

X = df.drop("label", axis=1).values

labels = df["label"].values

# -----------------------------
# Encode labels
# -----------------------------

encoder = LabelEncoder()

y = encoder.fit_transform(labels)

np.save("image_labels.npy", encoder.classes_)

y = to_categorical(y)

print("Classes:", len(encoder.classes_))

# -----------------------------
# Train/Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training:", X_train.shape)
print("Testing :", X_test.shape)

# -----------------------------
# Build Model
# -----------------------------

model = Sequential()

model.add(Dense(256, activation="relu", input_shape=(126,)))
model.add(Dropout(0.3))

model.add(Dense(128, activation="relu"))
model.add(Dropout(0.3))

model.add(Dense(64, activation="relu"))

model.add(Dense(y.shape[1], activation="softmax"))

# -----------------------------
# Compile
# -----------------------------

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# -----------------------------
# Train
# -----------------------------

early = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

print("\nTraining...\n")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=100,
    batch_size=32,
    callbacks=[early]
)

# -----------------------------
# Evaluate
# -----------------------------

loss, accuracy = model.evaluate(X_test, y_test)

print("\nAccuracy:", accuracy)

# -----------------------------
# Save
# -----------------------------

model.save("image_model.keras")

print("\nModel Saved!")

print("Labels Saved!")