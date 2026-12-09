import os
os.environ["QT_QPA_PLATFORM"] = "xcb"

import math
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

def fist_closed():
    wrist = hand_landmarks[0]
    finger_pairs = [(12, 10), (16, 14), (20, 18)]

    for tip_id, pip_id in finger_pairs:
        tip = hand_landmarks[tip_id]
        pip = hand_landmarks[pip_id]

        tip_dist = math.hypot(tip.x - wrist.x, tip.y - wrist.y)
        pip_dist = math.hypot(pip.x - wrist.x, pip.y - wrist.y)

        if tip_dist > pip_dist:
            return False

    return True

base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_tracking_confidence=0.5,
    running_mode=vision.RunningMode.VIDEO,
)
detector = vision.HandLandmarker.create_from_options(options)

mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing = mp.tasks.vision.drawing_utils
mp_drawing_styles = mp.tasks.vision.drawing_styles

cap = cv2.VideoCapture(0)
frame_timestamp_ms = 0

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    frame_timestamp_ms += 33
    result = detector.detect_for_video(mp_image, frame_timestamp_ms)

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            mp_drawing.draw_landmarks(
                rgb_frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style(),
            )

            # Calculate pinch percentage inside the loop
            thumb = hand_landmarks[4]
            index = hand_landmarks[8]
            middle = hand_landmarks[12]
            ring = hand_landmarks[16]
            pinky = hand_landmarks[20]
            wrist = hand_landmarks[0]
            index_mcp = hand_landmarks[5]

            pinch_dist = math.hypot(index.x - thumb.x, index.y - thumb.y)
            palm_size = math.hypot(index_mcp.x - wrist.x, index_mcp.y - wrist.y)

            if palm_size > 0 and fist_closed():
                ratio = pinch_dist / palm_size
                raw_pct = ((ratio - 0.20) / (1.10 - 0.20)) * 100
                pinch_pct = max(0, min(100, int(raw_pct)))
                pinch_dcm = pinch_pct/100
                #print(f"middle ring{MRSepration}")
                #print(f"ring pinky{RPSepration}")
                os.system(f"wpctl set-volume @DEFAULT_AUDIO_SINK@ {pinch_dcm}")

        frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)

    cv2.imshow("Hand Tracking", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

detector.close()
cap.release()
cv2.destroyAllWindows()