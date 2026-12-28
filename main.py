
import cv2
import mediapipe as mp
import time
import pyautogui

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ---------------- MODEL INITIALIZATION ----------------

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


# ---------------- WEBCAM INITIALIZATION ----------------

camera = cv2.VideoCapture(0)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_FPS, 30)
if not camera.isOpened():
    print("Cannot access webcam!")
    detector.close()
    exit()

print("AirControl: Hand detection started!")
print("Press Q or ESC to close.")


# ---------------- GESTURE RECOGNITION ----------------

def recognize_gesture(hand):

    fingers = [
        (8, 6),
        (12, 10),
        (16, 14),
        (20, 18)
    ]

    extended_fingers = 0

    for tip, joint in fingers:

        if hand[tip].y < hand[joint].y:
            extended_fingers += 1

    if extended_fingers == 4:
        return "OPEN PALM"

    elif extended_fingers == 0:
        return "CLOSED FIST"

    else:
        return "PARTIAL HAND"


# ---------------- HAND CONNECTIONS ----------------

connections = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


# ---------------- FINGER TRACKING SETTINGS ----------------

start_x = None

SWIPE_THRESHOLD = 0.12
SWIPE_COOLDOWN = 2.0

stable_frames = 0
STABLE_REQUIRED = 5

gesture_triggered = False

last_swipe_time = 0


# ---------------- MAIN LOOP ----------------

while True:

    success, frame = camera.read()

    if not success:
        print("Camera frame unavailable!")
        break

    # Mirror webcam
    frame = cv2.flip(frame, 1)

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # Detect hand
    timestamp_ms = time.monotonic_ns() // 1_000_000

    result = detector.detect_for_video(
        mp_image,
        timestamp_ms
    )

    # ---------------- HAND DETECTED ----------------

    if result.hand_landmarks:

        hand = result.hand_landmarks[0]

        gesture = recognize_gesture(hand)

        # Track ONLY index fingertip (landmark 8)
        finger_x = hand[8].x

        current_time = time.time()

        # ---------------- OPEN PALM ----------------

        if gesture == "OPEN PALM":

            if start_x is None:

                stable_frames += 1

                # Establish initial finger position
                if stable_frames >= STABLE_REQUIRED:

                    start_x = finger_x

            elif not gesture_triggered:

                # Calculate index finger movement
                movement = finger_x - start_x

                cv2.putText(
                    frame,
                    f"Finger Movement: {movement:.3f}",
                    (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

                # Check cooldown
                if current_time - last_swipe_time > SWIPE_COOLDOWN:

                    # ---------------- MOVE RIGHT ----------------

                    if movement > SWIPE_THRESHOLD:

                        gesture = "FINGER RIGHT"

                        pyautogui.hotkey("alt", "tab")
                        time.sleep(0.3)
                        print("Switched to next application!")

                        gesture_triggered = True
                        last_swipe_time = current_time

                    # ---------------- MOVE LEFT ----------------

                    elif movement < -SWIPE_THRESHOLD:

                        gesture = "FINGER LEFT"

                        pyautogui.hotkey(
                            "alt",
                            "shift",
                            "tab"
                        )
                        time.sleep(0.3)
                        print("Switched to previous application!")

                        gesture_triggered = True
                        last_swipe_time = current_time

        # ---------------- RESET GESTURE ----------------

        else:

            start_x = None
            stable_frames = 0
            gesture_triggered = False

        # ---------------- DRAW HAND CONNECTIONS ----------------

        for start, end in connections:

            x1 = int(hand[start].x * frame.shape[1])
            y1 = int(hand[start].y * frame.shape[0])

            x2 = int(hand[end].x * frame.shape[1])
            y2 = int(hand[end].y * frame.shape[0])

            cv2.line(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

        # ---------------- DRAW LANDMARKS ----------------

        for point in hand:

            x = int(point.x * frame.shape[1])
            y = int(point.y * frame.shape[0])

            cv2.circle(
                frame,
                (x, y),
                5,
                (0, 0, 255),
                -1
            )

        # Highlight index fingertip
        index_x = int(hand[8].x * frame.shape[1])
        index_y = int(hand[8].y * frame.shape[0])

        cv2.circle(
            frame,
            (index_x, index_y),
            12,
            (255, 0, 255),
            -1
        )

        # Display gesture
        cv2.putText(
            frame,
            gesture,
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        # Display status
        if gesture_triggered:

            status = "Gesture completed - Close hand to reset"

        elif start_x is None:

            status = "Keep hand steady..."

        else:

            status = "Move index finger LEFT or RIGHT"

        cv2.putText(
            frame,
            status,
            (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

    # ---------------- NO HAND DETECTED ----------------

    else:

        start_x = None
        stable_frames = 0
        gesture_triggered = False

        cv2.putText(
            frame,
            "Show your hand",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    # ---------------- DISPLAY WINDOW ----------------

    cv2.imshow(
        "AirControl - Finger Tracking",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q") or key == 27:
        break


# ---------------- RELEASE RESOURCES ----------------

camera.release()
detector.close()
cv2.destroyAllWindows()

print("AirControl stopped!")
