import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical


# Dataset path
dataset_path = "dataset/ISL_CSLRT_Corpus/ISL_CSLRT_Corpus/Frames_Word_Level"


IMG_SIZE = 128

images = []
labels = []

# Get class names
classes = os.listdir(dataset_path)

print("Classes found:", len(classes))


# Load images
for label, word in enumerate(classes):

    folder = os.path.join(dataset_path, word)

    for file in os.listdir(folder):

        img_path = os.path.join(folder, file)

        img = cv2.imread(img_path)

        if img is not None:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

            images.append(img)
            labels.append(label)


print("Images loaded:", len(images))


# Convert to numpy
X = np.array(images) / 255.0
y = np.array(labels)


# One hot encoding
y = to_categorical(y)


# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# CNN model
model = Sequential([

    Conv2D(32,(3,3),activation="relu",
           input_shape=(IMG_SIZE,IMG_SIZE,3)),

    MaxPooling2D(),

    Conv2D(64,(3,3),activation="relu"),

    MaxPooling2D(),

    Flatten(),

    Dense(128,activation="relu"),

    Dropout(0.3),

    Dense(len(classes),activation="softmax")

])


model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)


# Train
model.fit(
    X_train,
    y_train,
    epochs=10,
    validation_data=(X_test,y_test)
)


# Save model
model.save("sign_model.h5")

print("Training completed. Model saved!")