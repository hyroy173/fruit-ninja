import pygame
import random
import math
import os
import cv2
import mediapipe as mp
import time

pygame.init()

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    num_hands=1,
    running_mode=VisionRunningMode.VIDEO
)
detector = HandLandmarker.create_from_options(options)
cap = cv2.VideoCapture(0)

# Setup screen
WIDTH, HEIGHT = 800, 600
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Fruit Ninja Clone")

# Load assets
ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")

def load_image(filename, scale=None):
    path = os.path.join(ASSETS_DIR, filename)
    if os.path.exists(path):
        try:
            img = pygame.image.load(path).convert_alpha()
            if scale:
                img = pygame.transform.smoothscale(img, scale)
            return img
        except Exception as e:
            print(f"Failed to load {filename}: {e}")
    # Fallback to colored rect if missing
    surf = pygame.Surface((50, 50), pygame.SRCALPHA)
    pygame.draw.circle(surf, (200, 50, 50), (25, 25), 25)
    return surf

# Images
background = load_image("background.png", (WIDTH, HEIGHT))

FRUIT_TYPES = ["apple", "banana", "coconut", "orange", "pineapple", "watermelon"]
fruit_images = {}
for f in FRUIT_TYPES:
    fruit_images[f] = {
        'whole': load_image(f"{f}.png"),
        'half1': load_image(f"{f}_half_1.png"),
        'half2': load_image(f"{f}_half_2.png")
    }

bomb_img = load_image("bomb.png")
explosion_img = load_image("explosion.png")

# Scale all images down uniformly as they might be large
TARGET_SIZE = 100
for key, imgs in fruit_images.items():
    for k, v in imgs.items():
        if v.get_width() > 150:
            scale_factor = TARGET_SIZE / max(v.get_width(), v.get_height())
            imgs[k] = pygame.transform.smoothscale(v, (int(v.get_width() * scale_factor), int(v.get_height() * scale_factor)))

if bomb_img.get_width() > 150:
    scale_factor = TARGET_SIZE / max(bomb_img.get_width(), bomb_img.get_height())
    bomb_img = pygame.transform.smoothscale(bomb_img, (int(bomb_img.get_width() * scale_factor), int(bomb_img.get_height() * scale_factor)))

splash_images = {
    'red': load_image("splash_red.png"),
    'orange': load_image("splash_orange.png"),
    'yellow': load_image("splash_yellow.png"),
    'transparent': load_image("splash_transparent.png"),
    'explosion': explosion_img
}
for k, v in splash_images.items():
    if v.get_width() > 150:
        scale_factor = TARGET_SIZE / max(v.get_width(), v.get_height())
        splash_images[k] = pygame.transform.smoothscale(v, (int(v.get_width() * scale_factor), int(v.get_height() * scale_factor)))

fruit_splashes = {
    'apple': 'red',
    'banana': 'yellow',
    'coconut': 'transparent',
    'orange': 'orange',
    'pineapple': 'yellow',
    'watermelon': 'red'
}

font = pygame.font.SysFont(None, 48)

# Core game state
score = 0

class EdibleItem:
    def __init__(self, item_type):
        self.item_type = item_type
        self.is_bomb = (item_type == 'bomb')
        self.sliced = False
        
        self.x = random.randint(150, WIDTH - 150)
        self.y = HEIGHT + 50
        
        target_x = WIDTH / 2
        self.vx = (target_x - self.x) * random.uniform(0.005, 0.015)
        self.vy = random.uniform(-14, -18)
        self.gravity = 0.25
        
        self.rotation = 0
        self.rotation_speed = random.uniform(-4, 4)
        
        if self.is_bomb:
            self.image = bomb_img
        else:
            self.image = fruit_images[item_type]['whole']

        self.rect = self.image.get_rect(center=(self.x, self.y))
        
        # approximate collision radius radius
        self.radius = max(self.rect.width, self.rect.height) / 2 * 0.8

    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.vy += self.gravity
        self.rotation += self.rotation_speed
        self.rect.center = (int(self.x), int(self.y))

    def draw(self, surface):
        rotated_image = pygame.transform.rotate(self.image, self.rotation)
        new_rect = rotated_image.get_rect(center=self.rect.center)
        surface.blit(rotated_image, new_rect.topleft)

class HalfItem:
    def __init__(self, image, x, y, vx, vy, rotation_speed):
        self.image = image
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.gravity = 0.25
        self.rotation = 0
        self.rotation_speed = rotation_speed

    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.vy += self.gravity
        self.rotation += self.rotation_speed

    def draw(self, surface):
        rotated_image = pygame.transform.rotate(self.image, self.rotation)
        new_rect = rotated_image.get_rect(center=(int(self.x), int(self.y)))
        surface.blit(rotated_image, new_rect.topleft)

class SplashItem:
    def __init__(self, color_key, x, y):
        self.image = splash_images.get(color_key, splash_images['transparent'])
        self.rect = self.image.get_rect(center=(int(x), int(y)))
        self.timer = 30
        
    def draw(self, surface):
        self.image.set_alpha(int((self.timer / 30) * 255))
        surface.blit(self.image, self.rect.topleft)
        self.timer -= 1

active_items = []
half_items = []
blade_points = []
splashes = [] # to hold splash images

clock = pygame.time.Clock()
spawn_timer = 0
running = True

def spawn():
    global spawn_timer
    spawn_timer -= 1
    if spawn_timer <= 0:
        spawn_timer = random.randint(30, 70)
        # spawn 1 to 3 items
        count = random.randint(1, 3)
        for _ in range(count):
            if random.random() < 0.15:
                active_items.append(EdibleItem('bomb'))
            else:
                active_items.append(EdibleItem(random.choice(FRUIT_TYPES)))

def dist_segment_to_point(p1, p2, p):
    x1, y1 = p1
    x2, y2 = p2
    px, py = p
    
    line_mag = math.hypot(x2 - x1, y2 - y1)
    if line_mag == 0:
        return math.hypot(px - x1, py - y1)
        
    u = ((px - x1) * (x2 - x1) + (py - y1) * (y2 - y1)) / (line_mag ** 2)
    
    if u < 0:
        closest_point = (x1, y1)
    elif u > 1:
        closest_point = (x2, y2)
    else:
        closest_point = (x1 + u * (x2 - x1), y1 + u * (y2 - y1))
        
    return math.hypot(px - closest_point[0], py - closest_point[1])

def reset_game():
    pass # No longer needed

while running:
    ret, frame = cap.read()
    if ret:
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(time.time() * 1000)
        
        # Process the frame
        res = detector.detect_for_video(mp_image, timestamp_ms)
        
        if res and res.hand_landmarks:
            for marks in res.hand_landmarks:
                # Use index finger tip (landmark index 8)
                index_finger = marks[8]
                x = int(index_finger.x * WIDTH)
                y = int(index_finger.y * HEIGHT)
                
                blade_points.append((x, y))
                if len(blade_points) > 12:
                    blade_points.pop(0)
        else:
            blade_points.clear()

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    spawn()
    
    # update items
    for item in active_items[:]:
        item.update()
        
        # screen boundary logic
        if item.y > HEIGHT + 150 and item.vy > 0:
            active_items.remove(item)

        # intersection testing with the blade
        elif not item.sliced and len(blade_points) >= 2:
            # check distance from item center to the newest line segment
            p1 = blade_points[-2]
            p2 = blade_points[-1]
            
            dist = dist_segment_to_point(p1, p2, item.rect.center)
            if dist < item.radius:
                item.sliced = True
                if item.is_bomb:
                    score = max(0, score - 5)
                    splashes.append(SplashItem('explosion', item.x, item.y))
                    active_items.remove(item)
                else:
                    score += 1
                    
                    half1_img = fruit_images[item.item_type]['half1']
                    half2_img = fruit_images[item.item_type]['half2']
                    
                    half_items.append(HalfItem(half1_img, item.x - 20, item.y, item.vx - 3, item.vy, -6))
                    half_items.append(HalfItem(half2_img, item.x + 20, item.y, item.vx + 3, item.vy, 6))
                    
                    splash_color = fruit_splashes.get(item.item_type, 'transparent')
                    splashes.append(SplashItem(splash_color, item.x, item.y))
                    
                    active_items.remove(item)

        for half in half_items[:]:
            half.update()
            if half.y > HEIGHT + 150:
                half_items.remove(half)

    # Rendering
    if background:
        screen.blit(background, (0, 0))
    else:
        screen.fill((50, 50, 50))
    
    for item in active_items:
        item.draw(screen)
        
    for splash in splashes[:]:
        splash.draw(screen)
        if splash.timer <= 0:
            splashes.remove(splash)
            
    for half in half_items:
        half.draw(screen)
        
    if len(blade_points) >= 2:
        pygame.draw.lines(screen, (220, 0, 0), False, blade_points, 8)

    score_surf = font.render(f"Score: {score}", True, (255, 255, 255))
    screen.blit(score_surf, (20, 20))

    pygame.display.flip()
    clock.tick(60)

pygame.quit()
if cap.isOpened():
    cap.release()
