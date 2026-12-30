import cv2
import mediapipe as mp
import numpy as np

hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1,
                                 min_detection_confidence=0.5)


def extract(image):
    result = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if not result.multi_hand_landmarks:
        return None
    points = np.array([[p.x, p.y, p.z] for p in result.multi_hand_landmarks[0].landmark],
                      dtype=np.float32)
    points -= points[0]                      # measure from the wrist
    points /= np.abs(points).max() or 1.0    # ignore hand size
    return points.flatten()
