import os

import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, request, render_template_string

from features import extract

BASE = os.path.dirname(os.path.abspath(__file__))
model = tf.keras.models.load_model(os.path.join(BASE, "model.keras"))
with open(os.path.join(BASE, "labels.txt")) as f:
    labels = f.read().strip()

app = Flask(__name__)
X, Y, W, H = 0, 40, 300, 360   # same box as app.py
MIN_SCORE = 0.70  # below this, show "Not sure"

PAGE = """
<!doctype html>
<title>Sign Language Recognition</title>
<h2>Show a sign inside the box</h2>
<canvas id="view" width="640" height="480"></canvas>
<h1 id="out">Starting...</h1>
<script>
const video = document.createElement('video');
const view = document.getElementById('view').getContext('2d');
const out = document.getElementById('out');
const frame = document.createElement('canvas');
frame.width = 640; frame.height = 480;

navigator.mediaDevices.getUserMedia({video: {width: 640, height: 480}})
  .then(s => { video.srcObject = s; video.play(); draw(); predict(); })
  .catch(e => out.textContent = 'Camera error: ' + e.message);

function draw() {
  view.drawImage(video, 0, 0, 640, 480);
  view.strokeStyle = 'white'; view.lineWidth = 2;
  view.strokeRect({{x}}, {{y}}, {{w}}, {{h}});
  requestAnimationFrame(draw);
}

function predict() {
  if (!video.videoWidth) return setTimeout(predict, 300);
  frame.getContext('2d').drawImage(video, 0, 0, 640, 480);
  frame.toBlob(async blob => {
    try {
      const r = await fetch('/predict', {method: 'POST', body: blob});
      out.textContent = await r.text();
    } catch (e) { out.textContent = 'Server not reachable'; }
    setTimeout(predict, 300);
  }, 'image/png');
}
</script>
"""


@app.route("/")
def index():
    return render_template_string(PAGE, x=X, y=Y, w=W, h=H)


@app.route("/predict", methods=["POST"])
def predict():
    frame = cv2.imdecode(np.frombuffer(request.data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return "Invalid image", 400
    features = extract(frame[Y:Y + H, X:X + W])
    if features is None:
        return "No hand detected"
    scores = model(features[None, :], training=False).numpy()[0]
    best = int(scores.argmax())
    if scores[best] < MIN_SCORE:
        return "Not sure"
    return f"{labels[best]} ({scores[best] * 100:.0f}%)"


if __name__ == "__main__":
    app.run(debug=False, threaded=False)
