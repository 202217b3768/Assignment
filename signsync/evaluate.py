"""Tests the trained model on pictures it has never seen (the Test folder)."""
import csv
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from features import extract

BASE = os.path.dirname(os.path.abspath(__file__))
TEST = os.path.join(BASE, "Test")
if not os.path.isdir(TEST):
    raise SystemExit("No Test folder. Run: python app.py test")

model = tf.keras.models.load_model(os.path.join(BASE, "model.keras"))
with open(os.path.join(BASE, "labels.txt")) as f:
    labels = f.read().strip()

matrix = np.zeros((len(labels), len(labels)), dtype=int)
no_hand = {letter: 0 for letter in labels}
for i, letter in enumerate(labels):
    folder = os.path.join(TEST, letter)
    if not os.path.isdir(folder):
        continue
    for name in os.listdir(folder):
        image = cv2.imread(os.path.join(folder, name))
        if image is None:
            continue
        features = extract(image)
        if features is None:
            no_hand[letter] += 1
            continue
        scores = model(features[None, :], training=False).numpy()[0]
        matrix[i, int(scores.argmax())] += 1

total = matrix.sum()
missed = sum(no_hand.values())
if total + missed == 0:
    raise SystemExit("No test pictures found. Run: python app.py test")

rows = [["Letter", "Pictures", "Correct", "No hand found", "Accuracy %"]]
for i, letter in enumerate(labels):
    count = int(matrix[i].sum()) + no_hand[letter]
    if count:
        rows.append([letter, count, int(matrix[i, i]), no_hand[letter],
                     round(100 * matrix[i, i] / count, 1)])
# A picture where no hand is found counts as wrong.
rows.append(["ALL", int(total) + missed, int(np.trace(matrix)), missed,
             round(100 * np.trace(matrix) / (total + missed), 1)])
for row in rows:
    print("".join(str(cell).ljust(15) for cell in row))
with open(os.path.join(BASE, "results.csv"), "w", newline="") as f:
    csv.writer(f).writerows(rows)

fig, ax = plt.subplots(figsize=(9, 8))
ax.imshow(matrix, cmap="Blues")
ax.set_xticks(range(len(labels)), list(labels))
ax.set_yticks(range(len(labels)), list(labels))
ax.set_xlabel("Predicted letter")
ax.set_ylabel("Actual letter")
ax.set_title("Confusion matrix")
for i in range(len(labels)):
    for j in range(len(labels)):
        if matrix[i, j]:
            ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=8,
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
fig.tight_layout()
fig.savefig(os.path.join(BASE, "confusion_matrix.png"), dpi=150)
print("Saved results.csv and confusion_matrix.png")
