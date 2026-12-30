import os
import string
import sys

import cv2
import numpy as np
from flask import Flask, request, render_template_string

app = Flask(__name__)
# "python app.py" saves training pictures; "python app.py test" saves test pictures
MODE = "Test" if "test" in sys.argv[1:] else "Image"
SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), MODE)
LETTERS = string.ascii_uppercase
for letter in LETTERS:
    os.makedirs(os.path.join(SAVE_DIR, letter), exist_ok=True)

X, Y, W, H = 0, 40, 300, 360  # the box your hand goes in

PAGE = """
<!doctype html>
<title>Collect sign gestures</title>
<h2>Keep your hand inside the box, then press a letter key (A-Z)</h2>
<canvas id="view" width="640" height="480"></canvas>
<p id="msg">Allow camera access to start.</p>
<script>
const video = document.createElement('video');
const view = document.getElementById('view').getContext('2d');
const msg = document.getElementById('msg');
const frame = document.createElement('canvas');
frame.width = 640; frame.height = 480;

navigator.mediaDevices.getUserMedia({video: {width: 640, height: 480}})
  .then(s => { video.srcObject = s; video.play(); draw(); msg.textContent = 'Ready'; })
  .catch(e => msg.textContent = 'Camera error: ' + e.message);

function draw() {
  view.drawImage(video, 0, 0, 640, 480);
  view.strokeStyle = 'white'; view.lineWidth = 2;
  view.strokeRect({{x}}, {{y}}, {{w}}, {{h}});
  requestAnimationFrame(draw);
}

document.addEventListener('keydown', e => {
  const k = e.key.toUpperCase();
  if (!/^[A-Z]$/.test(k) || e.ctrlKey || e.metaKey || !video.videoWidth) return;
  frame.getContext('2d').drawImage(video, 0, 0, 640, 480);
  frame.toBlob(async blob => {
    const r = await fetch('/save/' + k, {method: 'POST', body: blob});
    msg.textContent = await r.text();
  }, 'image/png');
});
</script>
"""


@app.route("/")
def index():
    return render_template_string(PAGE, x=X, y=Y, w=W, h=H)


@app.route("/save/<letter>", methods=["POST"])
def save(letter):
    if len(letter) != 1 or letter not in LETTERS:
        return "Invalid letter", 400
    frame = cv2.imdecode(np.frombuffer(request.data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return "Invalid image", 400
    folder = os.path.join(SAVE_DIR, letter)
    n = len(os.listdir(folder))
    while os.path.exists(os.path.join(folder, f"{n}.png")):
        n += 1
    cv2.imwrite(os.path.join(folder, f"{n}.png"), frame[Y:Y + H, X:X + W])
    return f"Saved {MODE}/{letter}/{n}.png ({len(os.listdir(folder))} pictures)"


if __name__ == "__main__":
    app.run(debug=False)
