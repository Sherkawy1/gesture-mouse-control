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
CALIBRATION_SECONDS = 2.5
FIST_HOLD_FRAMES = 8
TOGGLE_COOLDOWN = 0.8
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
    SCREEN_W, SCREEN_H = _root.winfo_screenwidth(), _root.winfo_screenheight()
    _root.destroy()
except Exception:
    SCREEN_W, SCREEN_H = 1920, 1080

prev_x, prev_y = 0, 0
tracking_enabled = True
left_pinched = False
right_pinched = False
is_dragging = False
last_right_click_time = 0
fist_counter = 0
last_toggle_time = 0
finger_history = [deque(maxlen=STABILITY_FRAMES) for _ in range(5)]


def distance(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def raw_fingers_up(landmarks):
    tips = [4, 8, 12, 16, 20]
    fingers = []

    if landmarks[tips[0]][0] > landmarks[tips[0] - 1][0]:
        fingers.append(1)
    else:
        fingers.append(0)

    for tip_id in tips[1:]:
        if landmarks[tip_id][1] < landmarks[tip_id - 2][1]:
            fingers.append(1)
        else:
            fingers.append(0)
    return fingers


def stabilize(raw):
    stable = []
    for i in range(5):
        finger_history[i].append(raw[i])
        ones = sum(finger_history[i])
        total = len(finger_history[i])
        stable.append(1 if ones > total / 2 else 0)
    return stable


def reset_state():
    global fist_counter, left_pinched, right_pinched, is_dragging
    fist_counter = 0
    left_pinched = False
    right_pinched = False
    if is_dragging:
        mouse.release(Button.left)
        is_dragging = False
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
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)
            if result.multi_hand_landmarks:
                hl = result.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)
                h, w, _ = frame.shape
                lm = [(int(p.x * w), int(p.y * h)) for p in hl.landmark]
                palm = max(distance(lm[0], lm[9]), 1)
                d = distance(lm[4], lm[8]) / palm
                samples.append(d)

            remaining = max(0, int(seconds - (time.time() - start)) + 1)
            cv2.putText(frame, phase_label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 255), 2)
            cv2.putText(frame, f"{remaining}s  |  Press 's' to skip", (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow("Hand Gesture Mouse Control", frame)
            if cv2.waitKey(1) & 0xFF == ord('s'):
                return None
        return samples

    open_samples = collect("Calibration: Open Hand", CALIBRATION_SECONDS)
    if open_samples is None or len(open_samples) < 5:
        return PINCH_CLOSE_RATIO, PINCH_OPEN_RATIO

    close_samples = collect("Calibration: Pinch Thumb and Index", CALIBRATION_SECONDS)
    if close_samples is None or len(close_samples) < 5:
        return PINCH_CLOSE_RATIO, PINCH_OPEN_RATIO

    open_avg = sum(open_samples) / len(open_samples)
    close_avg = sum(close_samples) / len(close_samples)

    if open_avg - close_avg < 0.05:
        return PINCH_CLOSE_RATIO, PINCH_OPEN_RATIO

    close_ratio = close_avg + (open_avg - close_avg) * 0.35
    open_ratio = close_avg + (open_avg - close_avg) * 0.60

    return close_ratio, open_ratio


def main():
    global prev_x, prev_y, tracking_enabled
    global left_pinched, right_pinched, is_dragging, last_right_click_time
    global fist_counter, last_toggle_time

    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    if not cap.isOpened():
        return

    close_ratio, open_ratio = calibrate_pinch(cap)

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb_frame)

        status_text = ""

        if result.multi_hand_landmarks:
            hand_landmarks = result.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            h, w, _ = frame.shape
            lm_list = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks.landmark]

            raw = raw_fingers_up(lm_list)
            thumb, index, middle, ring, pinky = stabilize(raw)

            wrist = lm_list[0]
            thumb_tip = lm_list[4]
            index_tip = lm_list[8]
            middle_tip = lm_list[12]
            middle_mcp = lm_list[9]

            palm_size = max(distance(wrist, middle_mcp), 1)


            is_stop_gesture = (thumb == 1 and index == 1 and middle == 1 and ring == 0 and pinky == 0)

            if is_stop_gesture:
                fist_counter += 1
            else:
                fist_counter = 0

            now = time.time()
            if fist_counter >= FIST_HOLD_FRAMES and (now - last_toggle_time) > TOGGLE_COOLDOWN:
                tracking_enabled = not tracking_enabled
                last_toggle_time = now
                fist_counter = 0
                left_pinched = False
                right_pinched = False
                if is_dragging:
                    mouse.release(Button.left)
                    is_dragging = False

            if not tracking_enabled:
                status_text = "PAUSED"

            else:

                x = np.interp(index_tip[0], (FRAME_MARGIN, FRAME_W - FRAME_MARGIN), (0, SCREEN_W))
                y = np.interp(index_tip[1], (FRAME_MARGIN, FRAME_H - FRAME_MARGIN), (0, SCREEN_H))

                curr_x = prev_x + (x - prev_x) / SMOOTHING
                curr_y = prev_y + (y - prev_y) / SMOOTHING

                mouse.position = (curr_x, curr_y)
                prev_x, prev_y = curr_x, curr_y

                d_left = distance(thumb_tip, index_tip) / palm_size
                d_right = distance(index_tip, middle_tip) / palm_size


                if d_left < close_ratio:
                    if not is_dragging:
                        mouse.press(Button.left)
                        is_dragging = True
                    status_text = "Dragging..."
                elif d_left > open_ratio and is_dragging:
                    mouse.release(Button.left)
                    is_dragging = False
                    status_text = "Dropped"

                
                if not right_pinched and d_right < close_ratio:
                    if now - last_right_click_time > CLICK_COOLDOWN:
                        mouse.click(Button.right, 1)
                        last_right_click_time = now
                        if not status_text:
                            status_text = "Right Click"
                    right_pinched = True
                elif right_pinched and d_right > open_ratio:
                    right_pinched = False

                color = (0, 255, 0)
                if is_dragging:
                    color = (0, 0, 255)
                elif right_pinched:
                    color = (255, 0, 0)

                cv2.circle(frame, index_tip, 10, color, cv2.FILLED)
                cv2.line(frame, thumb_tip, index_tip, (255, 0, 255), 1)
                cv2.line(frame, index_tip, middle_tip, (255, 255, 0), 1)

                cv2.putText(frame, f"d_left={d_left:.2f} d_right={d_right:.2f}",
                            (20, FRAME_H - 15), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (200, 200, 200), 1)

                if not status_text:
                    status_text = "Moving"

        else:
            reset_state()

        if status_text:
            cv2.putText(frame, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2)

        if not tracking_enabled:
            cv2.putText(frame, "TRACKING OFF", (20, 70), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 0, 255), 2)

        cv2.imshow("Hand Gesture Mouse Control", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()