import os

import cv2
import numpy as np
import tensorflow as tf

from features import extract

BASE = os.path.dirname(os.path.abspath(__file__))
IMAGES = os.path.join(BASE, "Image")

labels, X, y = [], [], []
for letter in sorted(os.listdir(IMAGES)):
    folder = os.path.join(IMAGES, letter)
    rows = []
    for name in os.listdir(folder):
        image = cv2.imread(os.path.join(folder, name))
        if image is not None:
            features = extract(image)
            if features is not None:
                rows.append(features)
    if rows:
        print(f"{letter}: {len(rows)} usable pictures")
        X += rows
        y += [len(labels)] * len(rows)
        labels.append(letter)

if len(labels) < 2:
    raise SystemExit("Capture pictures for at least 2 letters first.")

X, y = np.array(X), np.array(y)
order = np.random.default_rng(42).permutation(len(X))
X, y = X[order], y[order]
split = int(len(X) * 0.8)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(63,)),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(len(labels), activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X[:split], y[:split], validation_data=(X[split:], y[split:]), epochs=60, batch_size=32)

model.save(os.path.join(BASE, "model.keras"))
with open(os.path.join(BASE, "labels.txt"), "w") as f:
    f.write("".join(labels))
print("Saved model.keras and labels.txt")
