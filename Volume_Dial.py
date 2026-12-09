import os
os.environ["QT_QPA_PLATFORM"] = "xcb"

import math
import subprocess
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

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

prev_angle = None
DEADZONE_DEG = 2.0
SENSITIVITY = 0.05

def get_current_volume():
    out = subprocess.check_output(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"], text=True)
    val = float(out.split()[1])
    return f"{int(round(val * 100))}%"

vol_text = get_current_volume()

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    frame_timestamp_ms += 33
    result = detector.detect_for_video(mp_image, frame_timestamp_ms)

    dial_status = "DIAL: UNLOCKED (Open)"

    if result.hand_landmarks:
        h, w, _ = frame.shape
        for hand_landmarks in result.hand_landmarks:
            mp_drawing.draw_landmarks(
                rgb_frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style(),
            )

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

            def get_finger_knob_angle():
                thumb = hand_landmarks[4]
                index = hand_landmarks[8]
                # Angle of the axis between thumb tip and index tip
                return math.degrees(
                    math.atan2(index.y - thumb.y, index.x - thumb.x)
                )

            # Draw visual knob axis between thumb and index
            t_pt = (int(hand_landmarks[4].x * w), int(hand_landmarks[4].y * h))
            i_pt = (int(hand_landmarks[8].x * w), int(hand_landmarks[8].y * h))
            cv2.line(rgb_frame, t_pt, i_pt, (255, 255, 0), 3)

            if fist_closed():
                dial_status = "DIAL: ENGAGED (Twist Fingers)"
                curr_angle = get_finger_knob_angle()
                if prev_angle is not None:
                    delta = curr_angle - prev_angle

                    if delta > 180:
                        delta -= 360
                    elif delta < -180:
                        delta += 360

                    if abs(delta) > DEADZONE_DEG:
                        step = abs(delta) * SENSITIVITY
                        if delta > 0:
                            os.system(f"wpctl set-volume -l 1.0 @DEFAULT_AUDIO_SINK@ {step:.3f}+")
                        else:
                            os.system(f"wpctl set-volume @DEFAULT_AUDIO_SINK@ {step:.3f}-")
                        vol_text = get_current_volume()

                prev_angle = curr_angle
            else:
                prev_angle = None

        frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
    else:
        prev_angle = None

    color = (0, 255, 0) if "ENGAGED" in dial_status else (0, 165, 255)
    cv2.putText(frame, dial_status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(frame, f"Volume: {vol_text}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    cv2.imshow("Volume Dial", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

detector.close()
cap.release()
cv2.destroyAllWindows()