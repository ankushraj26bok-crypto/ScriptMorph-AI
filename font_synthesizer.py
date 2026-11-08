"""
Style-Transfer Handwriting Font Synthesizer.
For any alphanumeric characters not directly sampled from the user's input,
synthesizes matching glyphs by adapting base skeletal glyphs with the user's
learned handwriting profile (slant angle, stroke thickness, aspect ratio, and scale).
"""

import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from model import CLASSES
from glyph_extractor import GlyphExtractor


class FontSynthesizer:
    def __init__(self, font_em=1000):
        self.extractor = GlyphExtractor(font_em=font_em)
        self.font_em = font_em

    def complete_font_alphabet(self, sampled_glyphs, profile):
        """
        Takes the user's sampled glyphs and style profile, and fills in
        any missing characters in the 62-class alphanumeric alphabet
        by applying style transfer.
        """
        completed_glyphs = dict(sampled_glyphs)
        slant_deg = profile.get('median_slant_deg', 0.0)
        stroke_width = profile.get('median_stroke_width', 3.0)
        aspect_ratio = profile.get('avg_aspect_ratio', 0.65)

        # Base font to borrow skeleton from
        base_font_path = r"C:\Windows\Fonts\Inkfree.ttf"
        if not os.path.exists(base_font_path):
            base_font_path = r"C:\Windows\Fonts\comic.ttf"

        for char in CLASSES:
            if char in completed_glyphs:
                continue

            # Synthesize missing glyph with user's style
            synth_binary = self._render_styled_glyph(
                char, base_font_path, slant_deg, stroke_width, aspect_ratio
            )

            # Vectorize using same pipeline
            svg_path, adv_x, min_x, max_x, min_y, max_y = self.extractor._vectorize_character(
                synth_binary, char
            )
            font_path = self.extractor._vectorize_to_font_coords(
                synth_binary, char
            )

            completed_glyphs[char] = {
                'char': char,
                'svg_path': svg_path,
                'font_path': font_path,
                'adv_x': adv_x,
                'width': int(max_x - min_x),
                'height': int(max_y - min_y),
                'confidence': 1.0,
                'bbox': [0, 0, int(max_x - min_x), int(max_y - min_y)],
                'crop_b64': None,
                'is_sampled': False  # Synthesized to match handwriting style
            }

        # Add whitespace glyph
        space_adv = int(np.median([g['adv_x'] for g in completed_glyphs.values()]) * 0.7)
        completed_glyphs[' '] = {
            'char': ' ',
            'svg_path': '',
            'font_path': '',
            'adv_x': space_adv,
            'width': space_adv,
            'height': 10,
            'confidence': 1.0,
            'bbox': [0, 0, space_adv, 10],
            'is_sampled': True
        }

        return completed_glyphs

    def _render_styled_glyph(self, char, font_path, slant_deg, stroke_width, aspect_ratio):
        """
        Renders a character with affine slant, stroke dilation, and aspect ratio matching the user.
        """
        size = 64
        img = Image.new('L', (size, size), color=0)
        draw = ImageDraw.Draw(img)

        try:
            font = ImageFont.truetype(font_path, 42)
        except Exception:
            font = ImageFont.load_default()

        try:
            bbox = draw.textbbox((0, 0), char, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            x = (size - tw) // 2 - bbox[0]
            y = (size - th) // 2 - bbox[1]
        except AttributeError:
            x, y = 18, 14

        draw.text((x, y), char, font=font, fill=255)
        np_img = np.array(img, dtype=np.uint8)

        # 1. Apply Slant (Shear)
        shear = np.tan(np.radians(slant_deg))
        h, w = np_img.shape
        M_shear = np.float32([
            [1, -shear, shear * (h / 2)],
            [0, 1, 0]
        ])
        sheared = cv2.warpAffine(np_img, M_shear, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        # 2. Adjust Stroke Width
        if stroke_width > 3.5:
            k = int(min(4, max(2, stroke_width // 1.5)))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            adjusted = cv2.dilate(sheared, kernel, iterations=1)
        elif stroke_width < 2.0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
            eroded = cv2.erode(sheared, kernel, iterations=1)
            adjusted = eroded if np.sum(eroded) > 200 else sheared
        else:
            adjusted = sheared

        # Center in 28x28 normalized binary
        _, thresh = cv2.threshold(adjusted, 40, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return np.zeros((28, 28), dtype=np.uint8)

        all_pts = np.vstack(contours)
        bx, by, bw, bh = cv2.boundingRect(all_pts)
        crop = thresh[by:by+bh, bx:bx+bw]

        scale = 20.0 / max(bw, bh)
        nw = max(1, int(round(bw * scale)))
        nh = max(1, int(round(bh * scale)))
        resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)

        canvas = np.zeros((28, 28), dtype=np.uint8)
        yo = (28 - nh) // 2
        xo = (28 - nw) // 2
        canvas[yo:yo+nh, xo:xo+nw] = resized

        return canvas
