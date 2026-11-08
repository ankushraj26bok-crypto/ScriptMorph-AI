"""
Font Conversion & Typography Rendering Engine.
Converts recognized handwritten characters into digital typography fonts,
handles custom font styling, lined notebook / parchment paper effects,
high-resolution image generation, and SVG vector glyph extraction.
"""

import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# Curated Typography Font Families
FONT_STYLES = {
    'caveat': {
        'name': 'Caveat (Natural Cursive)',
        'category': 'handwriting',
        'css_family': "'Caveat', cursive",
        'fallback_win': r"C:\Windows\Fonts\Inkfree.ttf",
    },
    'pacifico': {
        'name': 'Pacifico (Brush Script)',
        'category': 'script',
        'css_family': "'Pacifico', cursive",
        'fallback_win': r"C:\Windows\Fonts\FRSCRIPT.TTF",
    },
    'dancing_script': {
        'name': 'Dancing Script (Calligraphy)',
        'category': 'calligraphy',
        'css_family': "'Dancing Script', cursive",
        'fallback_win': r"C:\Windows\Fonts\SCRIPTBL.TTF",
    },
    'patrick_hand': {
        'name': 'Patrick Hand (Neat Schoolbook)',
        'category': 'handwriting',
        'css_family': "'Patrick Hand', cursive",
        'fallback_win': r"C:\Windows\Fonts\comic.ttf",
    },
    'playfair': {
        'name': 'Playfair Display (Editorial Serif)',
        'category': 'serif',
        'css_family': "'Playfair Display', serif",
        'fallback_win': r"C:\Windows\Fonts\georgia.ttf",
    },
    'roboto': {
        'name': 'Roboto (Modern Sans)',
        'category': 'sans',
        'css_family': "'Roboto', sans-serif",
        'fallback_win': r"C:\Windows\Fonts\arial.ttf",
    },
    'inter': {
        'name': 'Inter (Clean Technical)',
        'category': 'sans',
        'css_family': "'Inter', sans-serif",
        'fallback_win': r"C:\Windows\Fonts\calibri.ttf",
    },
    'courier': {
        'name': 'Courier Prime (Typewriter)',
        'category': 'monospace',
        'css_family': "'Courier Prime', monospace",
        'fallback_win': r"C:\Windows\Fonts\cour.ttf",
    },
    'cinzel': {
        'name': 'Cinzel (Classical Roman)',
        'category': 'display',
        'css_family': "'Cinzel', serif",
        'fallback_win': r"C:\Windows\Fonts\times.ttf",
    }
}

PAPER_STYLES = {
    'white': {'bg': (255, 255, 255), 'text': (20, 20, 20), 'type': 'plain'},
    'lined': {'bg': (253, 251, 247), 'text': (28, 43, 76), 'type': 'lined'},
    'grid': {'bg': (250, 250, 252), 'text': (30, 30, 30), 'type': 'grid'},
    'parchment': {'bg': (247, 237, 212), 'text': (66, 40, 14), 'type': 'parchment'},
    'dark': {'bg': (24, 26, 32), 'text': (240, 240, 245), 'type': 'dark'}
}

PAPER_FORMATS = {
    'a4': {
        'id': 'a4',
        'name': 'A4 Sheet (210 x 297mm)',
        'width': 820,
        'height': 1160,
        'margin_top': 75,
        'margin_bottom': 70,
        'margin_left': 65,
        'margin_right': 45,
        'has_header': True,
        'rule_margin_x': 85
    },
    'letter': {
        'id': 'letter',
        'name': 'US Letter (8.5 x 11 in)',
        'width': 820,
        'height': 1060,
        'margin_top': 70,
        'margin_bottom': 65,
        'margin_left': 65,
        'margin_right': 45,
        'has_header': True,
        'rule_margin_x': 85
    },
    'notebook': {
        'id': 'notebook',
        'name': 'Ruled Notebook Sheet',
        'width': 800,
        'height': 1020,
        'margin_top': 65,
        'margin_bottom': 60,
        'margin_left': 65,
        'margin_right': 40,
        'has_header': True,
        'rule_margin_x': 80
    },
    'continuous': {
        'id': 'continuous',
        'name': 'Continuous Roll (Single Sheet)',
        'width': 860,
        'height': None,
        'margin_top': 40,
        'margin_bottom': 40,
        'margin_left': 45,
        'margin_right': 40,
        'has_header': False,
        'rule_margin_x': 65
    }
}


class FontConverter:
    def __init__(self, fonts_dir=None):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.fonts_dir = fonts_dir or os.path.join(base_dir, 'fonts')
        os.makedirs(self.fonts_dir, exist_ok=True)

    def get_font_object(self, font_key, size=32):
        """
        Loads the best matching font object from local fonts directory or Windows fonts.
        """
        font_info = FONT_STYLES.get(font_key, FONT_STYLES['roboto'])
        fallback_path = font_info.get('fallback_win', r"C:\Windows\Fonts\arial.ttf")

        # Check local fonts directory first
        local_ttf = os.path.join(self.fonts_dir, f"{font_key}.ttf")
        if os.path.exists(local_ttf):
            try:
                return ImageFont.truetype(local_ttf, size)
            except Exception:
                pass

        # Check system fallback
        if os.path.exists(fallback_path):
            try:
                return ImageFont.truetype(fallback_path, size)
            except Exception:
                pass

        # Fallback to default
        try:
            return ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", size)
        except Exception:
            return ImageFont.load_default()

    def render_to_image(self, text, font_key='caveat', font_size=36, paper_style='lined',
                        text_color=None, width=900, padding=50):
        """
        Renders recognized text onto an authentic paper canvas in the selected font.
        """
        paper_info = PAPER_STYLES.get(paper_style, PAPER_STYLES['white'])
        bg_color = paper_info['bg']
        fg_color = text_color if text_color else paper_info['text']

        font = self.get_font_object(font_key, size=font_size)

        # Wrap text into lines
        lines = text.split('\n')
        wrapped_lines = []
        dummy_img = Image.new('RGB', (1, 1))
        dummy_draw = ImageDraw.Draw(dummy_img)

        max_content_w = width - 2 * padding
        for line in lines:
            if not line.strip():
                wrapped_lines.append("")
                continue

            words = line.split(' ')
            cur_line = []
            for w in words:
                test_str = " ".join(cur_line + [w])
                try:
                    bbox = dummy_draw.textbbox((0, 0), test_str, font=font)
                    w_px = bbox[2] - bbox[0]
                except AttributeError:
                    w_px = len(test_str) * (font_size * 0.6)

                if w_px > max_content_w and cur_line:
                    wrapped_lines.append(" ".join(cur_line))
                    cur_line = [w]
                else:
                    cur_line.append(w)
            if cur_line:
                wrapped_lines.append(" ".join(cur_line))

        line_height = int(font_size * 1.6)
        total_h = max(400, padding * 2 + len(wrapped_lines) * line_height + 40)

        # Create canvas
        canvas = Image.new('RGB', (width, total_h), color=bg_color)
        draw = ImageDraw.Draw(canvas)

        # Draw paper background effects
        if paper_info['type'] == 'lined':
            # Blue horizontal ruled lines
            line_color = (215, 228, 245)
            y = padding + line_height
            while y < total_h - 20:
                draw.line([(padding - 15, y), (width - padding + 15, y)], fill=line_color, width=1)
                y += line_height

            # Red margin line
            margin_x = padding + 25
            draw.line([(margin_x, 15), (margin_x, total_h - 15)], fill=(240, 180, 180), width=2)
            text_start_x = margin_x + 20
        elif paper_info['type'] == 'grid':
            grid_color = (230, 235, 242)
            step = 25
            for gx in range(padding, width - padding, step):
                draw.line([(gx, padding), (gx, total_h - padding)], fill=grid_color, width=1)
            for gy in range(padding, total_h - padding, step):
                draw.line([(padding, gy), (width - padding, gy)], fill=grid_color, width=1)
            text_start_x = padding + 10
        else:
            text_start_x = padding

        # Draw text lines
        cur_y = padding + 10
        for line_str in wrapped_lines:
            draw.text((text_start_x, cur_y), line_str, font=font, fill=fg_color)
            cur_y += line_height

        return canvas

    def generate_svg(self, text, font_key='caveat', font_size=32, paper_style='white'):
        """
        Generates high-definition vector SVG representation with embedded web fonts.
        """
        font_info = FONT_STYLES.get(font_key, FONT_STYLES['roboto'])
        paper_info = PAPER_STYLES.get(paper_style, PAPER_STYLES['white'])

        bg_hex = "#{:02x}{:02x}{:02x}".format(*paper_info['bg'])
        fg_hex = "#{:02x}{:02x}{:02x}".format(*paper_info['text'])

        lines = text.split('\n')
        line_height = int(font_size * 1.5)
        total_h = max(350, 80 + len(lines) * line_height)
        width = 800

        text_elements = []
        cur_y = 60
        for l in lines:
            safe_text = l.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
            text_elements.append(
                f'<text x="50" y="{cur_y}" font-family="{font_info["css_family"]}" '
                f'font-size="{font_size}px" fill="{fg_hex}">{safe_text}</text>'
            )
            cur_y += line_height

        svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {total_h}" width="{width}" height="{total_h}">
  <defs>
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Caveat:wght@500;700&amp;family=Dancing+Script:wght@600&amp;family=Pacifico&amp;family=Patrick+Hand&amp;family=Playfair+Display:ital,wght@0,600;1,400&amp;family=Roboto:wght@400;500&amp;family=Inter:wght@400;600&amp;family=Courier+Prime&amp;family=Cinzel:wght@600&amp;display=swap');
    </style>
  </defs>
  <rect width="100%" height="100%" fill="{bg_hex}" rx="12" />
  {"".join(text_elements)}
</svg>'''
        return svg

    def extract_handwriting_glyphs(self, segmented_chars):
        """
        Extracts vector contours from each segmented character to produce
        custom SVG glyphs of the user's handwriting.
        """
        glyphs = []
        for item in segmented_chars:
            crop = item.img_28x28
            # Invert so stroke is foreground
            binary = (crop * 255).astype(np.uint8)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            paths = []
            for cnt in contours:
                if len(cnt) < 3:
                    continue
                d_str = f"M {cnt[0][0][0]} {cnt[0][0][1]} "
                for pt in cnt[1:]:
                    d_str += f"L {pt[0][0]} {pt[0][1]} "
                d_str += "Z"
                paths.append(d_str)

            glyphs.append({
                'bbox': item.bbox,
                'svg_paths': paths,
                'char': getattr(item, 'predicted_char', '?'),
                'confidence': getattr(item, 'confidence', 0.0)
            })
        return glyphs
