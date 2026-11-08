"""
Vector & Bitmap Renderer for User-Sampled Handwriting Fonts.
Renders newly typed text documents and full font specimen sheets using the
exact vector glyphs sampled from the user's handwriting.
"""

import io
import base64
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from font_engine import PAPER_STYLES


class CustomFontRenderer:
    def __init__(self, font_em=1000):
        self.font_em = font_em

    def render_text_svg(self, text, glyph_dict, font_size=36, paper_style='lined',
                        text_color=None, max_width=900, padding=40):
        """
        Renders arbitrary user-typed text using the user's sampled vector glyph paths into an SVG.
        """
        paper_info = PAPER_STYLES.get(paper_style, PAPER_STYLES['white'])
        bg_hex = "#{:02x}{:02x}{:02x}".format(*paper_info['bg'])
        fg_hex = "#{:02x}{:02x}{:02x}".format(*(text_color if text_color else paper_info['text']))

        scale = font_size / float(self.font_em)
        line_height = int(font_size * 1.55)
        space_width = int(350 * scale)

        paths = []
        cur_x = padding
        cur_y = padding + 20

        max_content_x = max_width - padding

        lines = text.split('\n')
        for line in lines:
            cur_x = padding
            for char in line:
                if char == ' ':
                    cur_x += space_width
                    continue

                glyph = glyph_dict.get(char) or glyph_dict.get('?')
                if not glyph or not glyph.get('svg_path'):
                    cur_x += space_width
                    continue

                adv = int(glyph.get('adv_x', 500) * scale)

                # Check line wrap
                if cur_x + adv > max_content_x and cur_x > padding:
                    cur_x = padding
                    cur_y += line_height

                # Append glyph path positioned at (cur_x, cur_y)
                path_d = glyph['svg_path']
                paths.append(
                    f'<path d="{path_d}" transform="translate({cur_x:.1f}, {cur_y:.1f}) scale({scale:.4f})" '
                    f'fill="{fg_hex}" stroke="{fg_hex}" stroke-width="0.5" />'
                )

                cur_x += adv + 2  # slight tracking

            cur_y += line_height

        total_h = max(350, cur_y + padding)

        # Build Paper lines for lined/grid style
        bg_elements = []
        if paper_info['type'] == 'lined':
            y_line = padding + line_height
            while y_line < total_h - 20:
                bg_elements.append(
                    f'<line x1="{padding - 15}" y1="{y_line}" x2="{max_width - padding + 15}" y2="{y_line}" stroke="#d7e4f5" stroke-width="1" />'
                )
                y_line += line_height
            margin_x = padding + 25
            bg_elements.append(
                f'<line x1="{margin_x}" y1="15" x2="{margin_x}" y2="{total_h - 15}" stroke="#f0b4b4" stroke-width="2" />'
            )

        svg_out = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {max_width} {total_h}" width="{max_width}" height="{total_h}">
  <rect width="100%" height="100%" fill="{bg_hex}" rx="12" />
  {"".join(bg_elements)}
  {"".join(paths)}
</svg>'''
        return svg_out, max_width, total_h

    def render_specimen_sheet(self, glyph_dict, font_name="MyHandwriting", profile=None):
        """
        Generates an aesthetic Font Specimen Sheet poster displaying all sampled
        and synthesized glyphs (A-Z, a-z, 0-9) created from the user's handwriting.
        """
        width = 960
        height = 700

        svg_glyphs = []
        scale = 0.048  # Scale 1000-unit glyph down to ~48px cell
        cell_w = 64
        cell_h = 75

        # Section 1: Uppercase A-Z (2 rows of 13)
        row1_x = 50
        y_start = 140

        def render_row(char_list, start_x, start_y):
            for idx, ch in enumerate(char_list):
                g = glyph_dict.get(ch)
                if not g or not g.get('svg_path'):
                    continue

                cx = start_x + (idx % 13) * (cell_w + 6)
                cy = start_y + (idx // 13) * (cell_h + 10)

                # Cell box
                is_sampled = g.get('is_sampled', False)
                box_border = "#8b5cf6" if is_sampled else "#303749"
                box_bg = "rgba(139, 92, 246, 0.12)" if is_sampled else "#181b24"

                svg_glyphs.append(
                    f'<rect x="{cx}" y="{cy}" width="{cell_w}" height="{cell_h}" rx="8" fill="{box_bg}" stroke="{box_border}" stroke-width="1.2" />'
                )

                # Glyph
                svg_glyphs.append(
                    f'<path d="{g["svg_path"]}" transform="translate({cx + 10}, {cy + 10}) scale({scale})" fill="#f0f3fa" />'
                )

                # Tiny label
                label_color = "#c4b5fd" if is_sampled else "#64748b"
                svg_glyphs.append(
                    f'<text x="{cx + cell_w - 6}" y="{cy + cell_h - 6}" font-family="sans-serif" font-size="10" font-weight="bold" fill="{label_color}" text-anchor="end">{ch}</text>'
                )

        # Uppercase
        render_row([chr(c) for c in range(ord('A'), ord('Z') + 1)], 50, y_start)

        # Lowercase
        render_row([chr(c) for c in range(ord('a'), ord('z') + 1)], 50, y_start + 180)

        # Digits
        render_row([str(d) for d in range(10)], 50, y_start + 360)

        num_sampled = sum(1 for g in glyph_dict.values() if g.get('is_sampled') and g.get('char') != ' ')

        svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">
  <defs>
    <style>
      .title {{ font-family: 'Inter', -apple-system, sans-serif; font-size: 24px; font-weight: 700; fill: #f0f3fa; }}
      .sub {{ font-family: 'Inter', -apple-system, sans-serif; font-size: 13px; fill: #8e99b0; }}
      .legend {{ font-family: 'Inter', -apple-system, sans-serif; font-size: 12px; font-weight: 500; }}
    </style>
  </defs>
  <rect width="100%" height="100%" fill="#0f1117" rx="14" />
  <rect x="20" y="20" width="{width - 40}" height="{height - 40}" rx="10" fill="#141720" stroke="#2b3142" stroke-width="1.5" />
  
  <!-- Header -->
  <text x="50" y="65" class="title">✨ Custom Handwriting Font Specimen: {font_name}</text>
  <text x="50" y="90" class="sub">Generated from your real handwritten input using Computer Vision &amp; Vector Glyph Sampling</text>

  <!-- Legend -->
  <rect x="{width - 320}" y="52" width="14" height="14" rx="3" fill="rgba(139, 92, 246, 0.4)" stroke="#8b5cf6" />
  <text x="{width - 295}" y="64" class="legend" fill="#c4b5fd">Sampled from Input ({num_sampled})</text>

  <rect x="{width - 320}" y="76" width="14" height="14" rx="3" fill="#181b24" stroke="#303749" />
  <text x="{width - 295}" y="88" class="legend" fill="#8e99b0">Synthesized Style ({62 - num_sampled})</text>

  <!-- Section Headers -->
  <text x="50" y="130" font-family="sans-serif" font-size="12" font-weight="bold" fill="#8e99b0" letter-spacing="1">UPPERCASE (A - Z)</text>
  <text x="50" y="310" font-family="sans-serif" font-size="12" font-weight="bold" fill="#8e99b0" letter-spacing="1">LOWERCASE (a - z)</text>
  <text x="50" y="490" font-family="sans-serif" font-size="12" font-weight="bold" fill="#8e99b0" letter-spacing="1">NUMERALS (0 - 9)</text>

  <!-- Glyphs -->
  {"".join(svg_glyphs)}
</svg>'''
        return svg
