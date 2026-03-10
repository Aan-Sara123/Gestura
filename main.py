import cv2
import mediapipe as mp
import pyautogui
import math
import time

# webcam
cap = cv2.VideoCapture(0)

# mediapipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# screen size
screen_w, screen_h = pyautogui.size()

click_delay = 0.4
last_click = 0

while True:

    success, frame = cap.read()
    frame = cv2.flip(frame, 1)

    frame_h, frame_w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            landmarks = hand_landmarks.landmark

            # index finger tip
            index_x = int(landmarks[8].x * frame_w)
            index_y = int(landmarks[8].y * frame_h)

            # thumb tip
            thumb_x = int(landmarks[4].x * frame_w)
            thumb_y = int(landmarks[4].y * frame_h)

            # move mouse with index finger
            screen_x = screen_w * landmarks[8].x
            screen_y = screen_h * landmarks[8].y

            pyautogui.moveTo(screen_x, screen_y, duration=0.02)

            # distance between fingers
            distance = math.hypot(index_x - thumb_x, index_y - thumb_y)

            # OK gesture click
            if distance < 25:
                current_time = time.time()

                if current_time - last_click > click_delay:
                    pyautogui.click()
                    last_click = current_time

                    cv2.putText(frame, "OK CLICK",
                                (50, 50),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1,
                                (0, 255, 0),
                                2)

            # draw finger points
            cv2.circle(frame, (index_x, index_y), 10, (255, 0, 255), -1)
            cv2.circle(frame, (thumb_x, thumb_y), 10, (0, 255, 255), -1)

    cv2.imshow("Gesture Virtual Mouse", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()