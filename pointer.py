import os
import glob
import math
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ================= SETTINGS =================
MARGIN = 0.20      # ignore the outer 15% of the camera frame
SMOOTH = 0.3       # 0-1, lower = smoother but slower
TOLERANCE = 1.05   # raise (e.g. 1.15) if the curl check is too strict #ilher
last_tap_time = 0
pinch_was = False
DOUBLE_TAP_TIME = 2
# ============================================

# ================= basic vaules =================

# ================================================

# --- cursor backend: uinput on Wayland, pyautogui otherwise ---
ABS_MAX = 65535
WAYLAND = os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"

if WAYLAND:
    from evdev import UInput, AbsInfo, ecodes as e
    ui = UInput(
        {
            e.EV_KEY: [e.BTN_LEFT],
            e.EV_ABS: [
                (e.ABS_X, AbsInfo(0, 0, ABS_MAX, 0, 0, 0)),
                (e.ABS_Y, AbsInfo(0, 0, ABS_MAX, 0, 0, 0)),
            ],
            e.EV_KEY: [e.BTN_LEFT, e.BTN_RIGHT], 
            e.EV_ABS: [
                (e.ABS_X, AbsInfo(0, 0, ABS_MAX, 0, 0, 0)),
                (e.ABS_Y, AbsInfo(0, 0, ABS_MAX, 0, 0, 0)),
            ],
        },
        name="hand-mouse",
    )
    def click():
        ui.write(e.EV_KEY, e.BTN_LEFT, 1); ui.syn()
        ui.write(e.EV_KEY, e.BTN_LEFT, 0); ui.syn()

    def move(nx, ny):
        """nx, ny are 0..1 across the screen."""
        ui.write(e.EV_ABS, e.ABS_X, int(nx * ABS_MAX))
        ui.write(e.EV_ABS, e.ABS_Y, int(ny * ABS_MAX))
        ui.syn()

    def lbutton(down):
        ui.write(e.EV_KEY, e.BTN_LEFT, 1 if down else 0)
        ui.syn()
    
    def rbutton(down):
        ui.write(e.EV_KEY, e.BTN_RIGHT, 1 if down else 0)
        ui.syn()

else:
    if "XAUTHORITY" not in os.environ:
        xauth_files = glob.glob(f"/run/user/{os.getuid()}/xauth_*")
        if xauth_files:
            os.environ["XAUTHORITY"] = xauth_files[0]
        else:
            fallback = os.path.expanduser("~/.Xauthority")
            open(fallback, "a").close()
            os.environ["XAUTHORITY"] = fallback
    import pyautogui
    pyautogui.FAILSAFE = False
    pyautogui.PAUSE = 0
    screen_w, screen_h = pyautogui.size()

    def move(nx, ny):
        pyautogui.moveTo(int(nx * (screen_w - 1)), int(ny * (screen_h - 1)))
    
    def click():
        pyautogui.click()
    
    def lbutton(down):
        if down:
            pyautogui.mouseDown()
        else:
            pyautogui.mouseUp()

    def rbutton(down):
        if down:
            pyautogui.mouseDown(button='right')
            print("right click :)")
        else:
            pyautogui.mouseUp(button='right')

print("Backend:", "uinput (Wayland)" if WAYLAND else "pyautogui (X11)")


def fist_closed(lm):
    """True when ring and pinky are curled. Edit the pairs to change which fingers count."""
    wrist = lm[0]
    for tip_id, pip_id in [(16, 14), (20, 18)]:
        tip = math.hypot(lm[tip_id].x - wrist.x, lm[tip_id].y - wrist.y)
        pip = math.hypot(lm[pip_id].x - wrist.x, lm[pip_id].y - wrist.y)
        if tip > pip * TOLERANCE:
            return False
    return True

def inpinched(lm):
    "checks if the thumb and index are close or not"
    hand_size = math.hypot(lm[0].x-lm[4].x, lm[0].y-lm[4].y)
    thindis = math.hypot(lm[4].x-lm[8].x, lm[4].y-lm[8].y)
    pinch_check = thindis/hand_size
    return pinch_check

def mipinched(lm):
    "checks if the thumb and middle are close or not"
    hand_size = math.hypot(lm[0].x-lm[4].x, lm[0].y-lm[4].y)
    thmidis = math.hypot(lm[4].x-lm[12].x, lm[4].y-lm[12].y)
    pinch_check = thmidis/hand_size
    return pinch_check

def pinch(pinch_check):
    if pinch_check < 0.15:
        return True

# --- MediaPipe setup ---
options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_tracking_confidence=0.5,
    running_mode=vision.RunningMode.VIDEO,
)
detector = vision.HandLandmarker.create_from_options(options)

mp_hands = mp.tasks.vision.HandLandmarksConnections
mp_drawing = mp.tasks.vision.drawing_utils
mp_styles = mp.tasks.vision.drawing_styles

cap = cv2.VideoCapture(0)
timestamp = 0
smooth_x, smooth_y = 0.5, 0.5

while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    timestamp += 33
    result = detector.detect_for_video(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp
    )

    if result.hand_landmarks:
        lm = result.hand_landmarks[0]
        mp_drawing.draw_landmarks(
            rgb, lm, mp_hands.HAND_CONNECTIONS,
            mp_styles.get_default_hand_landmarks_style(),
            mp_styles.get_default_hand_connections_style(),
        )

        if fist_closed(lm):
            if inpinched(lm) < 0.40 or mipinched(lm) < 0.40:
                p = lm[4]
                x = max(0.0, min(1.0, (p.x - MARGIN) / (1 - 2 * MARGIN)))
                y = max(0.0, min(1.0, (p.y - MARGIN) / (1 - 2 * MARGIN)))
                smooth_x += (x - smooth_x) * SMOOTH
                smooth_y += (y - smooth_y) * SMOOTH
                move(smooth_x, smooth_y)

            if pinch(inpinched(lm)):
                lbutton(True)
            else:
                lbutton(False)
            
            if mipinched(lm) < 0.18:
                rbutton(True)
            else:
                rbutton(False)
        
#            pinch_now = pinch(pinched(lm))
#            if pinch_now and not pinch_was:          # pinch just started = one tap
#                now = time.monotonic()
#                if now - last_tap_time < DOUBLE_TAP_TIME:
#                    click()                          # second tap in time = click
#                    last_tap_time = 0                # reset so a third tap doesn't click again
#                else:
#                    last_tap_time = now              # first tap, start the timer
#            pinch_was = pinch_now

    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.imshow("Hand Tracking", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

detector.close()
cap.release()
cv2.destroyAllWindows()
if WAYLAND:
    ui.close()