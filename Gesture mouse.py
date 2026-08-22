import cv2
import mediapipe as mp
import numpy as np
import math
import time
from collections import deque
from pynput.mouse import Controller, Button

CAM_INDEX = 0
FRAME_W, FRAME_H = 640, 480
FRAME_MARGIN = 100
SMOOTHING = 5
PINCH_CLOSE_RATIO = 0.35
PINCH_OPEN_RATIO = 0.55
CLICK_COOLDOWN = 0.3
DOUBLE_CLICK_TIME = 0.45
CALIBRATION_SECONDS = 2.5
STABILITY_FRAMES = 5

mouse = Controller()
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)

try:
    import tkinter as tk

    _root = tk.Tk()
    SCREEN_W = _root.winfo_screenwidth()
    SCREEN_H = _root.winfo_screenheight()
    _root.destroy()
except Exception:
    SCREEN_W, SCREEN_H = 1920, 1080

prev_x, prev_y = 0, 0

left_pinched = False
right_pinched = False

last_right_click_time = 0
last_left_pinch_time = 0
pending_left_click = False

finger_history = [
    deque(maxlen=STABILITY_FRAMES)
    for _ in range(5)
]


def distance(p1, p2):
    return math.hypot(
        p2[0] - p1[0],
        p2[1] - p1[1]
    )


def reset_state():
    global left_pinched
    global right_pinched

    left_pinched = False
    right_pinched = False

    for dq in finger_history:
        dq.clear()


def calibrate_pinch(cap):

    def collect(phase_label, seconds):

        samples = []
        start = time.time()

        while time.time() - start < seconds:

            ok, frame = cap.read()

            if not ok:
                continue

            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            result = hands.process(rgb)

            if result.multi_hand_landmarks:

                hl = result.multi_hand_landmarks[0]

                mp_draw.draw_landmarks(
                    frame,
                    hl,
                    mp_hands.HAND_CONNECTIONS
                )

                h, w, _ = frame.shape

                lm = [
                    (
                        int(p.x * w),
                        int(p.y * h)
                    )
                    for p in hl.landmark
                ]

                palm = max(
                    distance(lm[0], lm[9]),
                    1
                )

                d = (
                    distance(lm[4], lm[8])
                    / palm
                )

                samples.append(d)

            remaining = max(
                0,
                int(
                    seconds -
                    (time.time() - start)
                ) + 1
            )

            cv2.putText(
                frame,
                phase_label,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"{remaining}s  |  Press 's' to skip",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

            cv2.imshow(
                "Hand Gesture Mouse Control",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord('s'):
                return None

        return samples

    open_samples = collect(
        "Calibration: Open Hand",
        CALIBRATION_SECONDS
    )

    if open_samples is None or len(open_samples) < 5:
        return (
            PINCH_CLOSE_RATIO,
            PINCH_OPEN_RATIO
        )

    close_samples = collect(
        "Calibration: Pinch Thumb and Index",
        CALIBRATION_SECONDS
    )

    if close_samples is None or len(close_samples) < 5:
        return (
            PINCH_CLOSE_RATIO,
            PINCH_OPEN_RATIO
        )

    open_avg = (
        sum(open_samples)
        / len(open_samples)
    )

    close_avg = (
        sum(close_samples)
        / len(close_samples)
    )

    if open_avg - close_avg < 0.05:
        return (
            PINCH_CLOSE_RATIO,
            PINCH_OPEN_RATIO
        )

    close_ratio = (
        close_avg
        + (open_avg - close_avg) * 0.35
    )

    open_ratio = (
        close_avg
        + (open_avg - close_avg) * 0.60
    )

    return close_ratio, open_ratio


def main():

    global prev_x
    global prev_y
    global left_pinched
    global right_pinched
    global last_right_click_time
    global last_left_pinch_time
    global pending_left_click

    cap = cv2.VideoCapture(CAM_INDEX)

    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        FRAME_W
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        FRAME_H
    )

    if not cap.isOpened():
        return

    close_ratio, open_ratio = calibrate_pinch(cap)

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        result = hands.process(rgb_frame)

        status_text = ""

        now = time.time()

        if pending_left_click:
            if now - last_left_pinch_time > DOUBLE_CLICK_TIME:
                mouse.click(Button.left, 1)
                pending_left_click = False
                status_text = "Left Click"

        if result.multi_hand_landmarks:

            hand_landmarks = result.multi_hand_landmarks[0]

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            h, w, _ = frame.shape

            lm_list = [
                (
                    int(lm.x * w),
                    int(lm.y * h)
                )
                for lm in hand_landmarks.landmark
            ]

            wrist = lm_list[0]
            thumb_tip = lm_list[4]
            index_tip = lm_list[8]
            middle_tip = lm_list[12]
            middle_mcp = lm_list[9]

            palm_size = max(
                distance(
                    wrist,
                    middle_mcp
                ),
                1
            )

            x = np.interp(
                index_tip[0],
                (
                    FRAME_MARGIN,
                    FRAME_W - FRAME_MARGIN
                ),
                (
                    0,
                    SCREEN_W
                )
            )

            y = np.interp(
                index_tip[1],
                (
                    FRAME_MARGIN,
                    FRAME_H - FRAME_MARGIN
                ),
                (
                    0,
                    SCREEN_H
                )
            )

            curr_x = (
                prev_x
                + (x - prev_x) / SMOOTHING
            )

            curr_y = (
                prev_y
                + (y - prev_y) / SMOOTHING
            )

            mouse.position = (
                int(curr_x),
                int(curr_y)
            )

            prev_x = curr_x
            prev_y = curr_y

            d_left = (
                distance(
                    thumb_tip,
                    index_tip
                )
                / palm_size
            )

            d_right = (
                distance(
                    index_tip,
                    middle_tip
                )
                / palm_size
            )

            if (
                not left_pinched
                and d_left < close_ratio
            ):

                if (
                    pending_left_click
                    and now - last_left_pinch_time
                    <= DOUBLE_CLICK_TIME
                ):

                    mouse.click(
                        Button.left,
                        2
                    )

                    pending_left_click = False
                    status_text = "Double Click"

                else:

                    pending_left_click = True
                    last_left_pinch_time = now
                    status_text = "Click"

                left_pinched = True

            elif (
                left_pinched
                and d_left > open_ratio
            ):

                left_pinched = False

            if (
                not right_pinched
                and d_right < close_ratio
            ):

                if (
                    now - last_right_click_time
                    > CLICK_COOLDOWN
                ):

                    mouse.click(
                        Button.right,
                        1
                    )

                    last_right_click_time = now
                    status_text = "Right Click"

                right_pinched = True

            elif (
                right_pinched
                and d_right > open_ratio
            ):

                right_pinched = False

            color = (0, 255, 0)

            if left_pinched:
                color = (0, 0, 255)

            elif right_pinched:
                color = (255, 0, 0)

            cv2.circle(
                frame,
                index_tip,
                10,
                color,
                cv2.FILLED
            )

            cv2.line(
                frame,
                thumb_tip,
                index_tip,
                (255, 0, 255),
                2
            )

            cv2.line(
                frame,
                index_tip,
                middle_tip,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"d_left={d_left:.2f} d_right={d_right:.2f}",
                (
                    20,
                    FRAME_H - 15
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1
            )

            if not status_text:
                status_text = "Moving"

        else:

            reset_state()

        if status_text:

            cv2.putText(
                frame,
                status_text,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        cv2.imshow(
            "Hand Gesture Mouse Control",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
