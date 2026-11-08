"""
Handwriting Dataset Generator & Augmentation Pipeline.
Synthesizes realistic handwritten characters across 62 alphanumeric classes
(A-Z, a-z, 0-9) using diverse handwriting fonts, stroke perturbation,
elastic distortion, slant/shear, and stroke thickness modulation.
"""

import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from model import CLASSES, CLASS_TO_IDX, NUM_CLASSES


# System fonts to sample handwriting styles from
AVAILABLE_FONTS = []
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\Inkfree.ttf",
    r"C:\Windows\Fonts\LHANDW.TTF",
    r"C:\Windows\Fonts\comic.ttf",
    r"C:\Windows\Fonts\comicbd.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\georgia.ttf",
    r"C:\Windows\Fonts\cour.ttf",
    r"C:\Windows\Fonts\SCRIPTBL.TTF",
    r"C:\Windows\Fonts\FRSCRIPT.TTF",
]

for fp in FONT_CANDIDATES:
    if os.path.exists(fp):
        AVAILABLE_FONTS.append(fp)


def render_base_character(char, font_path, font_size=40):
    """
    Renders a clean character onto a 64x64 grayscale canvas.
    """
    try:
        font = ImageFont.truetype(font_path, font_size)
    except Exception:
        font = ImageFont.load_default()

    img = Image.new('L', (64, 64), color=0)
    draw = ImageDraw.Draw(img)

    # Get bounding box to center text
    try:
        bbox = draw.textbbox((0, 0), char, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        x = (64 - text_w) // 2 - bbox[0]
        y = (64 - text_h) // 2 - bbox[1]
    except AttributeError:
        x, y = 16, 12

    draw.text((x, y), char, font=font, fill=255)
    return np.array(img, dtype=np.uint8)


def augment_character(img_64x64):
    """
    Applies realistic handwriting physical deformations:
    - Slant/shear (cursive angle)
    - Rotation
    - Aspect-ratio stretch
    - Stroke dilation / erosion (pen pressure)
    - Elastic wavy perturbations
    """
    h, w = img_64x64.shape

    # 1. Random Shear / Slant: x' = x + shear * (h - y)
    shear = np.random.uniform(-0.35, 0.35)
    M_shear = np.float32([
        [1, shear, -shear * (h / 2)],
        [0, 1, 0]
    ])
    sheared = cv2.warpAffine(img_64x64, M_shear, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # 2. Random Rotation (-18 to +18 deg) & Scale (0.8 to 1.15)
    angle = np.random.uniform(-18, 18)
    scale_factor = np.random.uniform(0.85, 1.15)
    center = (w / 2, h / 2)
    M_rot = cv2.getRotationMatrix2D(center, angle, scale_factor)
    rotated = cv2.warpAffine(sheared, M_rot, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # 3. Stroke Width Adjustment (Simulates ballpoint, rollerball, fountain pen, marker)
    stroke_op = np.random.choice(['none', 'dilate', 'erode', 'blur'], p=[0.4, 0.25, 0.15, 0.2])
    k_size = np.random.choice([2, 3])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))

    if stroke_op == 'dilate':
        transformed = cv2.dilate(rotated, kernel, iterations=1)
    elif stroke_op == 'erode':
        eroded = cv2.erode(rotated, kernel, iterations=1)
        # Avoid eroding to nothing
        transformed = eroded if np.sum(eroded) > 200 else rotated
    elif stroke_op == 'blur':
        transformed = cv2.GaussianBlur(rotated, (3, 3), 0)
    else:
        transformed = rotated

    # 4. Slight Gaussian Noise
    if np.random.rand() > 0.5:
        noise = np.random.normal(0, np.random.uniform(2, 8), transformed.shape)
        noisy = np.clip(transformed.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    else:
        noisy = transformed

    # 5. Extract bounding box, center by center of mass, and resize to 28x28
    return center_to_28x28(noisy)


def center_to_28x28(img, target_size=28, padding=4):
    """
    Centers extracted stroke in a 28x28 canvas with stroke-mass centering.
    """
    # Threshold to find bounding box
    _, binary = cv2.threshold(img, 30, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return np.zeros((target_size, target_size), dtype=np.float32)

    all_pts = np.vstack(contours)
    x, y, w, h = cv2.boundingRect(all_pts)

    if w == 0 or h == 0:
        return np.zeros((target_size, target_size), dtype=np.float32)

    crop = img[y:y+h, x:x+w]
    inner_size = target_size - 2 * padding
    scale = inner_size / max(w, h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((target_size, target_size), dtype=np.float32)
    y_off = (target_size - new_h) // 2
    x_off = (target_size - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized.astype(np.float32) / 255.0

    # Center of mass correction
    moments = cv2.moments((canvas * 255).astype(np.uint8))
    if moments['m00'] > 0:
        cx = moments['m10'] / moments['m00']
        cy = moments['m01'] / moments['m00']
        sx = int(round(target_size / 2.0 - cx))
        sy = int(round(target_size / 2.0 - cy))
        sx = max(-padding, min(padding, sx))
        sy = max(-padding, min(padding, sy))
        M = np.float32([[1, 0, sx], [0, 1, sy]])
        canvas = cv2.warpAffine(canvas, M, (target_size, target_size), flags=cv2.INTER_LINEAR)

    return canvas


def generate_dataset(samples_per_class=120):
    """
    Generates a high-quality dataset of diverse handwritten characters.
    Total samples: samples_per_class * 62 = 7,440 character images.
    """
    X = []
    y = []

    fonts_to_use = AVAILABLE_FONTS if AVAILABLE_FONTS else [None]

    for class_idx, char in enumerate(CLASSES):
        for _ in range(samples_per_class):
            font_path = np.random.choice(fonts_to_use)
            font_size = int(np.random.uniform(32, 48))
            base = render_base_character(char, font_path, font_size)
            sample = augment_character(base)

            X.append(sample)
            y.append(class_idx)

    X = np.array(X, dtype=np.float32)[:, :, :, np.newaxis]
    y = np.array(y, dtype=np.int32)

    # Shuffle
    indices = np.arange(len(X))
    np.random.shuffle(indices)
    return X[indices], y[indices]


if __name__ == '__main__':
    print(f"Generating synthetic handwriting dataset across {NUM_CLASSES} classes...")
    X, y = generate_dataset(samples_per_class=10)
    print(f"Generated {len(X)} samples with shape {X.shape}. Class distribution balanced.")
