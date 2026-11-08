"""
W3C SVG Font File Generator & Typography Manifest Exporter.
Compiles user-sampled vector glyphs and synthesized characters into a standard
W3C SVG Font (.svg) file compatible with FontForge, Inkscape, and vector design suites.
"""

import xml.sax.saxutils as saxutils


class SVGFontGenerator:
    def __init__(self, font_name="CustomHandwriting", units_per_em=1000):
        self.font_name = font_name
        self.units_per_em = units_per_em
        self.ascent = 850
        self.descent = -150

    def generate_svg_font_file(self, glyph_dict, font_name=None):
        """
        Creates a complete, valid W3C SVG Font file.
        """
        name = font_name or self.font_name
        glyph_tags = []

        # Default missing glyph box
        missing_d = "M 50 0 L 50 700 L 450 700 L 450 0 Z M 100 50 L 400 50 L 400 650 L 100 650 Z"
        missing_glyph_tag = f'<missing-glyph horiz-adv-x="500" d="{missing_d}" />'

        for char, info in sorted(glyph_dict.items(), key=lambda x: str(x[0])):
            if char == ' ':
                adv = info.get('adv_x', 350)
                glyph_tags.append(f'<glyph unicode=" " horiz-adv-x="{adv}" />')
                continue

            font_path = info.get('font_path', '')
            if not font_path:
                continue

            adv_x = info.get('adv_x', 600)
            safe_unicode = saxutils.escape(char)
            # Glyph tag
            glyph_tag = (
                f'    <glyph unicode="{safe_unicode}" glyph-name="char_{ord(char)}" '
                f'horiz-adv-x="{adv_x}" d="{font_path}" />'
            )
            glyph_tags.append(glyph_tag)

        glyphs_str = "\n".join(glyph_tags)

        svg_font_content = f'''<?xml version="1.0" standalone="no"?>
<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd" >
<svg xmlns="http://www.w3.org/2000/svg">
  <defs>
    <font id="{name}" horiz-adv-x="600">
      <font-face font-family="{name}" units-per-em="{self.units_per_em}"
                 ascent="{self.ascent}" descent="{self.descent}"
                 cap-height="700" x-height="450" />
      {missing_glyph_tag}
{glyphs_str}
    </font>
  </defs>
</svg>'''
        return svg_font_content
