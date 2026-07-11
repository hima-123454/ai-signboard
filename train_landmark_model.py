import pandas as pd
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.utils import to_categorical


# -------------------------
# Load CSV
# -------------------------

data = pd.read_csv("landmarks_dataset.csv")

print("Samples:", len(data))


# -------------------------
# Features and Labels
# -------------------------

X = data.iloc[:,1:].values

labels = data.iloc[:,0].values


# -------------------------
# Encode labels
# -------------------------

encoder = LabelEncoder()

y = encoder.fit_transform(labels)

num_classes = len(encoder.classes_)

y = to_categorical(y)


# -------------------------
# Split
# -------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# -------------------------
# Build Model
# -------------------------

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(126,)),

    tf.keras.layers.Dense(256, activation="relu"),

    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(128, activation="relu"),

    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(num_classes, activation="softmax")

])


model.compile(

    optimizer="adam",

    loss="categorical_crossentropy",

    metrics=["accuracy"]

)


model.summary()


# -------------------------
# Train
# -------------------------

history = model.fit(

    X_train,

    y_train,

    validation_data=(X_test,y_test),

    epochs=30,

    batch_size=32

)


# -------------------------
# Save
# -------------------------

model.save("landmark_model.keras")


# Save class names

np.save("labels.npy", encoder.classes_)

print("\nTraining Completed!")
print("Model Saved.")