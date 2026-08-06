import cv2
import mediapipe as mp
import numpy as np

# --- MediaPipe Hands setup ---
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)
cap.set(3, 1280)  # width
cap.set(4, 720)   # height

# --- Colors (BGR format) ---
colors = {
    "Blue":   (255, 0, 0),
    "Green":  (0, 255, 0),
    "Red":    (0, 0, 255),
    "Yellow": (0, 255, 255),
}
color_names = list(colors.keys())

draw_color = colors["Blue"]
brush_thickness = 8
eraser_thickness = 40

# Canvas to draw on (persists across frames)
canvas = None

xp, yp = 0, 0  # previous finger position

def fingers_up(hand_landmarks, h, w):
    """Return list [thumb, index, middle, ring, pinky] -> 1 if up else 0"""
    tips = [4, 8, 12, 16, 20]
    lm = hand_landmarks.landmark
    fingers = []

    # Thumb (compare x since thumb moves sideways)
    if lm[tips[0]].x < lm[tips[0] - 1].x:
        fingers.append(1)
    else:
        fingers.append(0)

    # Other 4 fingers (compare y - tip above pip joint means "up")
    for tip_id in tips[1:]:
        if lm[tip_id].y < lm[tip_id - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return fingers

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    if canvas is None:
        canvas = np.zeros((h, w, 3), np.uint8)

    # --- Draw the top toolbar ---
    bar_h = 80
    seg_w = w // (len(color_names) + 2)  # + eraser + clear
    for i, name in enumerate(color_names):
        cv2.rectangle(frame, (i * seg_w, 0), ((i + 1) * seg_w, bar_h), colors[name], -1)
    # Eraser box
    eraser_idx = len(color_names)
    cv2.rectangle(frame, (eraser_idx * seg_w, 0), ((eraser_idx + 1) * seg_w, bar_h), (50, 50, 50), -1)
    cv2.putText(frame, "Eraser", (eraser_idx * seg_w + 10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    # Clear box
    clear_idx = len(color_names) + 1
    cv2.rectangle(frame, (clear_idx * seg_w, 0), ((clear_idx + 1) * seg_w, bar_h), (0, 0, 0), -1)
    cv2.putText(frame, "Clear", (clear_idx * seg_w + 15, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            lm = hand_landmarks.landmark
            index_tip = (int(lm[8].x * w), int(lm[8].y * h))
            middle_tip = (int(lm[12].x * w), int(lm[12].y * h))

            fingers = fingers_up(hand_landmarks, h, w)

            # --- Selection mode: index + middle up ---
            if fingers[1] == 1 and fingers[2] == 1:
                xp, yp = 0, 0
                cv2.rectangle(frame, index_tip, middle_tip, draw_color if draw_color != "ERASER" else (50,50,50), cv2.FILLED)

                if index_tip[1] < bar_h:
                    seg = index_tip[0] // seg_w
                    if seg < len(color_names):
                        draw_color = colors[color_names[seg]]
                    elif seg == eraser_idx:
                        draw_color = "ERASER"
                    elif seg == clear_idx:
                        canvas = np.zeros((h, w, 3), np.uint8)

            # --- Draw mode: only index up ---
            elif fingers[1] == 1 and fingers[2] == 0:
                cv2.circle(frame, index_tip, 10, (255, 255, 255), cv2.FILLED)
                if xp == 0 and yp == 0:
                    xp, yp = index_tip

                thickness = eraser_thickness if draw_color == "ERASER" else brush_thickness
                color = (0, 0, 0) if draw_color == "ERASER" else draw_color

                cv2.line(canvas, (xp, yp), index_tip, color, thickness)
                xp, yp = index_tip
            else:
                xp, yp = 0, 0

            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # --- Merge canvas onto frame ---
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY_INV)
    mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    frame = cv2.bitwise_and(frame, mask)
    frame = cv2.bitwise_or(frame, canvas)

    cv2.imshow("Air Canvas", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
