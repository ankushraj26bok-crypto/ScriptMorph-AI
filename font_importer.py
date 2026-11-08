"""
Pre-existing Font Importer for Handwriting Synthesis.
Imports TrueType (.ttf) or OpenType (.otf) font files (from uploaded files or system fonts),
renders all 62 alphanumeric characters (A-Z, a-z, 0-9), and extracts vector glyphs
so any digital font can be loaded as handwriting and styled with organic variations.
"""

import os
import io
import base64
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from model import CLASSES, UPPERCASE, LOWERCASE, DIGITS


SYSTEM_HANDWRITING_FONTS = {
    'inkfree': {
        'name': 'Ink Free (Gel Pen Handwriting)',
        'path': r"C:\Windows\Fonts\Inkfree.ttf",
    },
    'lucida': {
        'name': 'Lucida Handwriting (Cursive Script)',
        'path': r"C:\Windows\Fonts\LHANDW.TTF",
    },
    'comic': {
        'name': 'Comic Sans MS (Casual Print)',
        'path': r"C:\Windows\Fonts\comic.ttf",
    },
    'segoe_print': {
        'name': 'Segoe Print (Schoolbook Hand)',
        'path': r"C:\Windows\Fonts\segoepr.ttf",
    },
    'segoe_script': {
        'name': 'Segoe Script (Flowing Cursive)',
        'path': r"C:\Windows\Fonts\segoesc.ttf",
    },
    'freestyle': {
        'name': 'Freestyle Script (Brush Quick Script)',
        'path': r"C:\Windows\Fonts\FRSCRIPT.TTF",
    },
    'script_bold': {
        'name': 'Script MT Bold (Classic Calligraphy)',
        'path': r"C:\Windows\Fonts\SCRIPTBL.TTF",
    },
    'georgia': {
        'name': 'Georgia (Serif Print)',
        'path': r"C:\Windows\Fonts\georgia.ttf",
    },
    'calibri': {
        'name': 'Calibri (Neat Sans)',
        'path': r"C:\Windows\Fonts\calibri.ttf",
    }
}


class FontImporter:
    def __init__(self, render_size=90):
        self.render_size = render_size

    def get_available_system_fonts(self):
        """
        Returns list of system fonts currently present on this Windows machine.
        """
        available = []
        for key, info in SYSTEM_HANDWRITING_FONTS.items():
            if os.path.exists(info['path']):
                available.append({
                    'id': key,
                    'name': info['name'],
                    'path': info['path']
                })
        return available

    def import_from_font_source(self, font_source, font_name="ImportedFont"):
        """
        Imports a font from:
        - System font key string (e.g. 'inkfree', 'lucida')
        - File path string
        - Base64 encoded font file string (data:font/ttf;base64,...)
        - Binary bytes / io.BytesIO buffer

        Returns a dictionary mapping each of the 62 alphanumeric characters
        to its high-resolution letter image (Base64 data URL and numpy array).
        """
        font_obj = self._load_font_object(font_source)
        if font_obj is None:
            raise ValueError("Unable to load font from the provided source.")

        letter_images = {}
        letter_b64_dict = {}

        for char in CLASSES:
            img_np = self._render_char_to_image(char, font_obj)
            letter_images[char] = img_np

            # Encode as PNG data URL
            _, buf = cv2.imencode('.png', img_np)
            b64_str = base64.b64encode(buf).decode('utf-8')
            letter_b64_dict[char] = f"data:image/png;base64,{b64_str}"

        return {
            'font_name': font_name,
            'letter_images': letter_images,
            'letter_b64': letter_b64_dict,
            'num_characters': len(letter_images)
        }

    def _load_font_object(self, font_source):
        # 1. Check system font key
        if isinstance(font_source, str) and font_source in SYSTEM_HANDWRITING_FONTS:
            path = SYSTEM_HANDWRITING_FONTS[font_source]['path']
            if os.path.exists(path):
                return ImageFont.truetype(path, self.render_size)

        # 2. Check file path string
        if isinstance(font_source, str) and os.path.exists(font_source):
            return ImageFont.truetype(font_source, self.render_size)

        # 3. Check base64 string
        if isinstance(font_source, str) and (font_source.startswith('data:') or len(font_source) > 200):
            raw_b64 = font_source.split(',', 1)[1] if ',' in font_source else font_source
            font_bytes = base64.b64decode(raw_b64)
            return ImageFont.truetype(io.BytesIO(font_bytes), self.render_size)

        # 4. Check bytes buffer
        if isinstance(font_source, (bytes, bytearray)):
            return ImageFont.truetype(io.BytesIO(font_source), self.render_size)

        if isinstance(font_source, io.BytesIO):
            return ImageFont.truetype(font_source, self.render_size)

        return None

    def _render_char_to_image(self, char, font_obj, canvas_w=120, canvas_h=120):
        """
        Renders a single character into a centered binary/grayscale image
        with black ink on a white background.
        """
        img = Image.new('L', (canvas_w, canvas_h), color=255)
        draw = ImageDraw.Draw(img)

        try:
            bbox = draw.textbbox((0, 0), char, font=font_obj)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            x = (canvas_w - tw) // 2 - bbox[0]
            y = (canvas_h - th) // 2 - bbox[1]
        except AttributeError:
            x, y = 20, 20

        draw.text((x, y), char, font=font_obj, fill=0)
        return np.array(img, dtype=np.uint8)
