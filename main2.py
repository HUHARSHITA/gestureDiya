import cv2
import mediapipe as mp
import numpy as np
import pygame
import time
import random

# Initialize pygame mixer for sound
pygame.mixer.init()
try:
    diya_sound = pygame.mixer.Sound("assets/cracker.mp3")
except:
    diya_sound = None

# MediaPipe hands initialization
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Load diya images with alpha channels
diya_off = cv2.imread("assets/diya_off.png", cv2.IMREAD_UNCHANGED)  # PNG with alpha
diya_on = cv2.imread("assets/diya_on.png", cv2.IMREAD_UNCHANGED)

# Fireworks particle class
class Particle:
    def __init__(self, x, y, color):
        self.x = x
        self.y = y
        self.color = color
        self.radius = random.randint(13,16)
        self.life = 30
        self.vx = random.uniform(-15, 15)
        self.vy = random.uniform(-5, -1)
        self.alpha = 255
    
    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.vy += 0.15  # gravity
        self.life -= 1
        self.alpha = int(255 * (self.life / 30))
        self.radius = max(1, self.radius - 0.1)
    
    def draw(self, frame):
        if self.life > 0 and self.alpha > 0:
            overlay = frame.copy()
            cv2.circle(overlay, (int(self.x), int(self.y)), int(self.radius), self.color + (self.alpha,), -1, cv2.LINE_AA)
            cv2.addWeighted(overlay, self.alpha/255, frame, 1 - self.alpha/255, 0, frame)

# Fireworks animation manager
class Fireworks:
    def __init__(self):
        self.particles = []
        self.active = False
        self.start_time = 0
    
    def start(self, x, y):
        self.active = True
        self.start_time = time.time()
        colors = [
            (0,0,255),   # Red in BGR
            (255,0,0),   # Blue
            (0,255,255), # Yellow
            (0,255,0)    # Green
        ]
        # Create explosion particles with glowing effect
        for _ in range(50):
            c = random.choice(colors)
            self.particles.append(Particle(x, y, c))
    
    def update(self, frame):
        if not self.active:
            return
        for p in self.particles[:]:
            p.update()
            p.draw(frame)
            if p.life <= 0:
                self.particles.remove(p)
        # Stop animation after ~1.5 seconds
        if time.time() - self.start_time > 1.5:
            self.active = False
            self.particles.clear()

# Function to overlay PNG with alpha on BGR frame at (x,y)
def overlay_png_alpha(frame, png_img, x, y):
    h, w = png_img.shape[:2]
    if y+h > frame.shape[0] or x+w > frame.shape[1] or x < 0 or y < 0:
        return frame
    
    alpha_s = png_img[:, :, 3] / 255.0
    alpha_l = 1.0 - alpha_s
    
    for c in range(3):  # BGR channels
        frame[y:y+h, x:x+w, c] = (alpha_s * png_img[:, :, c] + alpha_l * frame[y:y+h, x:x+w, c])
    
    return frame

# Function to calculate distance between points
def distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

# Main
cap = cv2.VideoCapture(0)
fireworks = Fireworks()
diya_on_state = False
brightness = 0.3  # dims to start

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # mirror
    
    # Dimming or brightening background
    if diya_on_state and brightness < 1.0:
        brightness += 0.02
    elif not diya_on_state and brightness > 0.3:
        brightness -= 0.02
    frame = cv2.convertScaleAbs(frame, alpha=brightness, beta=0)

    h, w, _ = frame.shape

    # MediaPipe detection
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)
    
    snap_detected = False
    snap_pos = None

    if result.multi_hand_landmarks:
        hand_landmarks = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

        h_landmarks = []
        for lm in hand_landmarks.landmark:
            px, py = int(lm.x * w), int(lm.y * h)
            h_landmarks.append((px, py))
        # Index_tip = 8, Middle_tip = 12
        dist_fingers = distance(h_landmarks[8], h_landmarks[12])
        # Consider snap if distance less than threshold (e.g. 40 px) and close to diya area
        if dist_fingers < 40:
            snap_pos = h_landmarks[8]  # approx snap position
            # Check if snap is near diya center bottom
            diya_center_x = w // 2
            diya_center_y = h - diya_on.shape[0]//2 - 10
            snap_dist_to_diya = distance(snap_pos, (diya_center_x, diya_center_y))
            if snap_dist_to_diya < 150:
                snap_detected = True

    # Toggle diya on snap detection (with debounce)
    if snap_detected:
        if not hasattr(overlay_png_alpha, "last_snap_time"):
            overlay_png_alpha.last_snap_time = 0
        current_time = time.time()
        if current_time - overlay_png_alpha.last_snap_time > 1.0:  # prevent multiple toggles too fast
            diya_on_state = not diya_on_state
            overlay_png_alpha.last_snap_time = current_time
            if diya_on_state and diya_sound:
                diya_sound.play()
            if diya_on_state:
                fireworks.start(w//2, 100)

    # Overlay diya image
    diya_img = diya_on if diya_on_state else diya_off
    diya_x = w//2 - diya_img.shape[1]//2
    diya_y = h - diya_img.shape[0] - 10
    frame = overlay_png_alpha(frame, diya_img, diya_x, diya_y)

    # Show Shubh Deepawali text above diya if ON
    if diya_on_state:
        cv2.putText(frame, "Shubh Deepawali", (diya_x-50, diya_y-20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3, cv2.LINE_AA)
    
    # Show instruction text on top
    cv2.putText(frame, "Snap near the diya to toggle ON/OFF",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    # Update fireworks animation on top center
    fireworks.update(frame)

    cv2.imshow("Snap to Light - Shubh Deepawali", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC to exit
        break

hands.close()
cap.release()
cv2.destroyAllWindows()
