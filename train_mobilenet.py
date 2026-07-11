import os
import cv2
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from tensorflow.keras.utils import to_categorical
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


# ==========================
# Dataset Path
# ==========================

dataset_path = "dataset/ISL_CSLRT_Corpus/ISL_CSLRT_Corpus/Frames_Word_Level"

IMG_SIZE = 224


# ==========================
# Load Classes
# ==========================

classes = sorted(os.listdir(dataset_path))
num_classes = len(classes)

print("Classes:", num_classes)


# ==========================
# Load Images
# ==========================

X = []
y = []

for label, class_name in enumerate(classes):

    class_path = os.path.join(dataset_path, class_name)

    if not os.path.isdir(class_path):
        continue

    for image_name in os.listdir(class_path):

        image_path = os.path.join(class_path, image_name)

        img = cv2.imread(image_path)

        if img is None:
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        X.append(img)
        y.append(label)


X = np.array(X, dtype=np.float32)
X = preprocess_input(X)

y = np.array(y)
y = to_categorical(y, num_classes)

print("Images Loaded:", len(X))


# ==========================
# Train/Test Split
# ==========================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    shuffle=True
)


# ==========================
# Data Augmentation
# ==========================

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
])


# ==========================
# MobileNetV2 Base
# ==========================

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224,224,3)
)

base_model.trainable = False


# ==========================
# Build Model
# ==========================

inputs = tf.keras.Input(shape=(224,224,3))

x = data_augmentation(inputs)

x = base_model(x, training=False)

x = GlobalAveragePooling2D()(x)

x = Dropout(0.3)(x)

outputs = Dense(
    num_classes,
    activation="softmax"
)(x)

model = Model(inputs, outputs)


model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)


model.summary()


# ==========================
# Callbacks
# ==========================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    "sign_model.keras",
    save_best_only=True
)


# ==========================
# Train
# ==========================

history = model.fit(

    X_train,
    y_train,

    validation_data=(X_val, y_val),

    epochs=20,

    batch_size=16,

    callbacks=[
        early_stop,
        checkpoint
    ]

)


# ==========================
# Save Final Model
# ==========================

model.save("sign_model.keras")

print("\nTraining Complete!")
print("Model saved as sign_model.keras")