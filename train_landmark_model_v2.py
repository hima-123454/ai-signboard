import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical

# ----------------------------
# Load Dataset
# ----------------------------

df = pd.read_csv("landmarks_dataset.csv")

X = df.drop("label", axis=1).values
y = df["label"].values

print("Dataset Shape:", X.shape)

# ----------------------------
# Encode Labels
# ----------------------------

encoder = LabelEncoder()
y = encoder.fit_transform(y)

pickle.dump(
    encoder,
    open("landmark_labels.pkl", "wb")
)

y = to_categorical(y)

# ----------------------------
# Split
# ----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ----------------------------
# Build Better Model
# ----------------------------

model = Sequential()

model.add(Dense(512, activation='relu', input_shape=(126,)))
model.add(BatchNormalization())
model.add(Dropout(0.4))

model.add(Dense(256, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.3))

model.add(Dense(128, activation='relu'))
model.add(BatchNormalization())
model.add(Dropout(0.2))

model.add(Dense(y.shape[1], activation='softmax'))

# ----------------------------
# Compile
# ----------------------------

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# ----------------------------
# Train
# ----------------------------

history = model.fit(
    X_train,
    y_train,
    epochs=80,
    batch_size=16,
    validation_split=0.2
)

# ----------------------------
# Evaluate
# ----------------------------

loss, acc = model.evaluate(X_test, y_test)

print("\nAccuracy:", acc)

model.save("landmark_model_v2.h5")

print("\nModel Saved!")