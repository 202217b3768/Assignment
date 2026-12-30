# SignSync — Real-Time Sign Language Recognition

**Course:** BSDCHZC499T (Dissertation / Project Work)  
**Institution:** Birla Institute of Technology & Science (BITS), Pilani — WILP  
**Student:** Nathi Pavan (`202217B3768`)  
**Organization:** HCL Technologies, Hyderabad  

## Overview

SignSync is a computer-vision-based sign language recognition system built with Python, OpenCV, MediaPipe Hands, TensorFlow/Keras, and Flask. It captures hand gesture images via a browser-based webcam interface, extracts 21 3D hand landmarks (63 normalized features relative to the wrist), trains a lightweight Multi-Layer Perceptron (MLP) classifier, and performs real-time gesture-to-text recognition.

## Project Structure

```text
signsync/
├── app.py                              # Flask web app for capturing training (Image/) and test (Test/) gestures
├── features.py                         # MediaPipe Hands 21-landmark extraction & wrist-relative normalization (63 features)
├── train.py                            # TensorFlow/Keras MLP training script (outputs model.keras & labels.txt)
├── evaluate.py                         # Evaluates model on Test/ dataset; generates results.csv & confusion_matrix.png
├── recognize.py                        # Flask web app for live real-time sign recognition (threshold = 0.70)
├── requirements.txt                    # Pinned Python 3.11 dependencies
├── README.txt                          # Quick Windows setup & run commands
└── kaggle/
    └── signsync_kaggle_training.ipynb  # Kaggle-ready notebook for cloud GPU training & evaluation
```

## Quick Start (Windows, Python 3.11 64-bit)

```cmd
cd /d C:\signsync
py -3.11 -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
```

### 1. Capture Training & Test Gestures
```cmd
python app.py        # Capture training samples into Image/<LETTER>/
python app.py test   # Capture unseen test samples into Test/<LETTER>/
```
Open `http://127.0.0.1:5000` in Chrome/Edge, place your hand inside the ROI box `(0, 40, 300, 360)`, and press `A–Z`.

### 2. Train the Model
```cmd
python train.py
```
Outputs `model.keras` and `labels.txt`.

### 3. Evaluate on Unseen Test Set
```cmd
python evaluate.py
```
Outputs per-letter accuracy table (`results.csv`) and confusion matrix (`confusion_matrix.png`).

### 4. Live Recognition
```cmd
python recognize.py
```
Open `http://127.0.0.1:5000` to view real-time predictions with confidence scores.

## Kaggle Training Notebook

For cloud training on Kaggle (`https://www.kaggle.com/nathipavan`), upload `kaggle/signsync_kaggle_training.ipynb` to Kaggle Notebooks, attach an ASL/SignSync image dataset, run all cells, and download the generated `model.keras` and `labels.txt` into `C:\signsync\`.
