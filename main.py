
import cv2
import mediapipe as mp
import time
import pyautogui
import math

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==================================================
# MODEL INITIALIZATION
# ==================================================

model_path = "hand_landmarker.task"

base_options = python.BaseOptions(
    model_asset_path=model_path
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)


# ==================================================
# WEBCAM INITIALIZATION
# ==================================================

camera = cv2.VideoCapture(0)

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_FPS, 30)

if not camera.isOpened():
    print("Cannot access webcam!")
    detector.close()
    exit()

print("AirControl started!")
print("Press Q or ESC to close.")


# ==================================================
# KEYBOARD SETTINGS
# ==================================================

pyautogui.PAUSE = 0.05

# Current typing mode
typing_mode = "NUMBER"

# Number to special-character mapping
symbols = {
    "1": "!",
    "2": "@",
    "3": "#",
    "4": "$",
    "5": "%",
    "6": "^",
    "7": "&",
    "8": "*",
    "9": "(",
    "0": ")"
}

# Hold duration before typing
HOLD_DURATION = 0.8

# Gesture recognition settings
candidate_gesture = None
gesture_start_time = 0
gesture_fired = False

# Application switching settings
swipe_start_x = None
SWIPE_THRESHOLD = 0.12
SWIPE_COOLDOWN = 2.0

last_swipe_time = 0


# ==================================================
# HAND CONNECTIONS
# ==================================================

connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# ==================================================
# DISTANCE CALCULATION
# ==================================================

def calculate_distance(point1, point2):

    return math.sqrt(
        (point1.x - point2.x) ** 2 +
        (point1.y - point2.y) ** 2
    )


# ==================================================
# FINGER DETECTION
# ==================================================

def detect_fingers(hand):

    # Thumb detection
    thumb_tip = hand[4]
    thumb_ip = hand[3]
    index_mcp = hand[5]

    tip_distance = calculate_distance(
        thumb_tip, index_mcp
    )

    joint_distance = calculate_distance(
        thumb_ip, index_mcp
    )

    thumb_extended = (
        tip_distance > joint_distance * 1.25
    )

    # Other four fingers
    finger_pairs = [
        (8, 6),    # Index
        (12, 10),  # Middle
        (16, 14),  # Ring
        (20, 18)   # Pinky
    ]

    fingers = []

    for tip, joint in finger_pairs:

        if hand[tip].y < hand[joint].y:
            fingers.append(1)

        else:
            fingers.append(0)

    return (
        int(thumb_extended),
        fingers[0],
        fingers[1],
        fingers[2],
        fingers[3]
    )


# ==================================================
# GESTURE RECOGNITION
# ==================================================

def recognize_gesture(hand):

    fingers = detect_fingers(hand)

    gesture_mapping = {

        (0, 0, 0, 0, 0): "FIST",

        (0, 1, 0, 0, 0): "1",

        (0, 1, 1, 0, 0): "2",

        (0, 1, 1, 1, 0): "3",

        (0, 1, 1, 1, 1): "4",

        (1, 0, 0, 0, 0): "5",

        (1, 1, 0, 0, 0): "6",

        (1, 1, 1, 0, 0): "7",

        (1, 1, 1, 1, 0): "8",

        (1, 1, 1, 1, 1): "9",

        (0, 1, 0, 0, 1): "0",

        (1, 0, 0, 0, 1): "MODE"

    }

    return gesture_mapping.get(
        fingers,
        "UNKNOWN"
    )


# ==================================================
# TYPE CHARACTER
# ==================================================

def type_character(number):

    global typing_mode

    if typing_mode == "NUMBER":

        pyautogui.press(number)

        print("Typed:", number)

    else:

        pyautogui.hotkey(
            "shift",
            number
        )

        print("Typed:", symbols[number])


# ==================================================
# MAIN LOOP
# ==================================================

try:

    while True:

        success, frame = camera.read()

        if not success:

            print("Camera frame unavailable!")
            break

        # Mirror webcam
        frame = cv2.flip(frame, 1)

        # Convert to RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp_ms = time.monotonic_ns() // 1_000_000

        result = detector.detect_for_video(
            mp_image,
            timestamp_ms
        )

        current_time = time.time()

        # ==========================================
        # HAND DETECTED
        # ==========================================

        if result.hand_landmarks:

            hand = result.hand_landmarks[0]

            gesture = recognize_gesture(hand)

            finger_x = hand[8].x

            # ======================================
            # NEW GESTURE DETECTED
            # ======================================

            if gesture != candidate_gesture:

                candidate_gesture = gesture

                gesture_start_time = current_time

                gesture_fired = False

                if gesture == "9":

                    swipe_start_x = finger_x

                else:

                    swipe_start_x = None

            hold_time = (
                current_time - gesture_start_time
            )

            # ======================================
            # CLOSED FIST - RESET
            # ======================================

            if gesture == "FIST":

                swipe_start_x = None

                status = "Reset position - no typing"

            # ======================================
            # MODE SWITCH - SHAKA GESTURE
            # ======================================

            elif gesture == "MODE":

                if (
                    hold_time >= HOLD_DURATION
                    and not gesture_fired
                ):

                    if typing_mode == "NUMBER":

                        typing_mode = "SYMBOL"

                    else:

                        typing_mode = "NUMBER"

                    print(
                        "Typing mode:",
                        typing_mode
                    )

                    gesture_fired = True

                status = "Hold Shaka gesture to change mode"

            # ======================================
            # OPEN PALM - APPLICATION SWITCHING
            # ======================================

            elif gesture == "9":

                movement = (
                    finger_x - swipe_start_x
                )

                cv2.putText(
                    frame,
                    f"Finger Movement: {movement:.3f}",
                    (20, 150),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2
                )

                # Check swipe before typing 9
                if (
                    not gesture_fired
                    and current_time - last_swipe_time
                    > SWIPE_COOLDOWN
                ):

                    if movement > SWIPE_THRESHOLD:

                        pyautogui.hotkey(
                            "alt", "tab"
                        )

                        time.sleep(0.3)

                        print(
                            "Switched to next application!"
                        )

                        gesture_fired = True

                        last_swipe_time = current_time

                    elif movement < -SWIPE_THRESHOLD:

                        pyautogui.hotkey(
                            "alt", "shift", "tab"
                        )

                        time.sleep(0.3)

                        print(
                            "Switched to previous application!"
                        )

                        gesture_fired = True

                        last_swipe_time = current_time

                # If no swipe, type 9 after holding
                if (
                    not gesture_fired
                    and hold_time >= HOLD_DURATION
                ):

                    type_character("9")

                    gesture_fired = True

                status = "Open palm: swipe or hold for 9"

            # ======================================
            # NUMBER GESTURES
            # ======================================

            elif gesture in symbols:

                if (
                    hold_time >= HOLD_DURATION
                    and not gesture_fired
                ):

                    type_character(gesture)

                    gesture_fired = True

                status = (
                    f"Hold gesture: {gesture}"
                    if not gesture_fired
                    else "Character typed - change gesture"
                )

            # ======================================
            # UNKNOWN GESTURE
            # ======================================

            else:

                status = "Unknown gesture"

            # ======================================
            # DRAW HAND CONNECTIONS
            # ======================================

            for start, end in connections:

                x1 = int(
                    hand[start].x * frame.shape[1]
                )

                y1 = int(
                    hand[start].y * frame.shape[0]
                )

                x2 = int(
                    hand[end].x * frame.shape[1]
                )

                y2 = int(
                    hand[end].y * frame.shape[0]
                )

                cv2.line(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

            # Draw landmarks
            for point in hand:

                x = int(
                    point.x * frame.shape[1]
                )

                y = int(
                    point.y * frame.shape[0]
                )

                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    (0, 0, 255),
                    -1
                )

            # Highlight index finger
            index_x = int(
                hand[8].x * frame.shape[1]
            )

            index_y = int(
                hand[8].y * frame.shape[0]
            )

            cv2.circle(
                frame,
                (index_x, index_y),
                12,
                (255, 0, 255),
                -1
            )

            # ======================================
            # DISPLAY INFORMATION
            # ======================================

            cv2.putText(
                frame,
                f"Gesture: {gesture}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"MODE: {typing_mode}",
                (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                status,
                (20, 195),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

        # ==========================================
        # NO HAND DETECTED
        # ==========================================

        else:

            candidate_gesture = None

            gesture_start_time = 0

            gesture_fired = False

            swipe_start_x = None

            cv2.putText(
                frame,
                "Show your hand",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

        # ==========================================
        # DISPLAY WINDOW
        # ==========================================

        cv2.imshow(
            "AirControl - Gesture Keyboard",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:

            break


# ==================================================
# RELEASE RESOURCES
# ==================================================

finally:

    camera.release()

    detector.close()

    cv2.destroyAllWindows()

    print("AirControl stopped!")
