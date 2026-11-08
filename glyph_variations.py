"""
Glyph Variation & Biological Handwriting Dynamics Engine.
Generates multiple distinct stylistic alternates (Variant A, B, C) for each sampled letter,
and provides contextual rendering algorithms:
1. Contextual Alternate Glyphs (prevents identical consecutive letter repetition)
2. Intra-Word Letter Grouping & Tightening (eliminates isolated letters like 'a', uniting words into cohesive units)
3. Organic Letter Clustering & Proximity Dynamics (notebook-style tight kerning)
4. Natural Baseline Drift (organic sinusoidal writing wave)
5. Organic Angle Jitter (micro-rotations per letter)
6. Dynamic Pen Pressure (stroke thickness modulation)
"""

import math
import random
import cv2
import numpy as np


# Common English clusters & digraphs that naturally pull tight together in handwriting
TIGHT_CLUSTERS = {
    'th', 'he', 'in', 'er', 'an', 're', 'ed', 'on', 'es', 'st', 'en', 'at', 'to',
    'nt', 'ha', 'nd', 'ou', 'ea', 'ng', 'as', 'or', 'ti', 'is', 'et', 'it', 'ar',
    'te', 'se', 'hi', 'of', 'll', 'ee', 'oo', 'ss', 'tt', 'ff', 'pp', 'mm', 'nn',
    'ck', 'ch', 'sh', 'gh', 'wh', 'ph', 'qu', 'de', 'li', 'pl', 'bl', 'cl', 'fl',
    'ab', 'ac', 'ba', 'ca', 'da', 'ad', 'ap', 'pa', 'am', 'ma', 'al', 'la'
}


class PaginatedRenderResult(tuple):
    """
    Backwards-compatible tuple (combined_svg, variation_log)
    with rich attributes for multi-page pagination.
    """
    def __new__(cls, combined_svg, variation_log, pages_svg, total_pages, page_info):
        return super().__new__(cls, (combined_svg, variation_log))

    def __init__(self, combined_svg, variation_log, pages_svg, total_pages, page_info):
        self.rendered_svg = combined_svg
        self.variation_log = variation_log
        self.pages_svg = pages_svg
        self.total_pages = total_pages
        self.page_info = page_info


class GlyphVariationsEngine:
    def __init__(self, font_em=1000):
        self.font_em = font_em

    def generate_variants_for_glyphs(self, glyph_dict, profile):
        """
        Takes the base sampled glyph dictionary and generates 3 distinct stylistic variants:
        - Variant A: Base exact sampled glyph
        - Variant B: Casual Slant (altered slant, slight shear & dynamic baseline)
        - Variant C: Expressive / Compact (varied stroke thickness, subtle curvature tension)
        """
        varied_glyph_dict = {}

        for char, base_info in glyph_dict.items():
            if char == ' ':
                varied_glyph_dict[' '] = dict(base_info)
                varied_glyph_dict[' ']['variants'] = [base_info, base_info, base_info]
                continue

            base_svg = base_info.get('svg_path', '')
            base_font_path = base_info.get('font_path', '')
            adv_x = base_info.get('adv_x', 350)

            # Variant A: Exact base
            var_a = {
                'id': 'A',
                'name': 'Original Sample',
                'svg_path': base_svg,
                'font_path': base_font_path,
                'adv_x': adv_x,
                'slant_deg': 0.0,
                'scale_y': 1.0,
                'offset_y': 0
            }

            # Variant B: Casual Slant (+/- 4 to 7 deg slant, slightly stretched)
            var_b_svg, var_b_adv = self._create_slant_variant(base_svg, adv_x, slant_factor=0.08, scale_y=0.97)
            var_b = {
                'id': 'B',
                'name': 'Casual Slant',
                'svg_path': var_b_svg,
                'font_path': base_font_path,
                'adv_x': var_b_adv,
                'slant_deg': 4.5,
                'scale_y': 0.97,
                'offset_y': -8
            }

            # Variant C: Expressive / Compact (opposite slant adjustment, slight width adjustment)
            var_c_svg, var_c_adv = self._create_slant_variant(base_svg, adv_x, slant_factor=-0.05, scale_y=1.03)
            var_c = {
                'id': 'C',
                'name': 'Expressive Alternate',
                'svg_path': var_c_svg,
                'font_path': base_font_path,
                'adv_x': var_c_adv,
                'slant_deg': -3.0,
                'scale_y': 1.03,
                'offset_y': 6
            }

            entry = dict(base_info)
            entry['variants'] = [var_a, var_b, var_c]
            varied_glyph_dict[char] = entry

        return varied_glyph_dict

    def _create_slant_variant(self, svg_path, adv_x, slant_factor=0.08, scale_y=1.0):
        if not svg_path:
            return "", adv_x

        tokens = svg_path.split()
        out_tokens = []
        i = 0
        baseline_ref = 800.0

        while i < len(tokens):
            token = tokens[i]
            if token in ('M', 'L'):
                cmd = token
                try:
                    x = float(tokens[i + 1])
                    y = float(tokens[i + 2])
                    x_new = x + slant_factor * (baseline_ref - y)
                    y_new = y * scale_y
                    out_tokens.extend([cmd, f"{x_new:.1f}", f"{y_new:.1f}"])
                    i += 3
                except (IndexError, ValueError):
                    out_tokens.append(token)
                    i += 1
            else:
                out_tokens.append(token)
                i += 1

        new_svg = " ".join(out_tokens)
        new_adv = int(adv_x * (1.0 + abs(slant_factor) * 0.3))
        return new_svg, new_adv

    def render_varied_text_svg(self, text, glyph_dict, font_size=38, paper_style='lined',
                               paper_format='a4',
                               line_gap=1.65,
                               text_color=None, max_width=None, padding=None,
                               letter_spacing=0.0,
                               word_spacing=1.25,
                               prevent_collision=True,
                               enable_word_grouping=True,
                               word_grouping_tightness=0.85,
                               enable_alternates=True,
                               enable_letter_clustering=True,
                               clustering_intensity=0.75,
                               enable_baseline_jitter=True,
                               enable_angle_jitter=True,
                               enable_pressure_dynamics=True):
        """
        Renders user-typed text applying all selected biological variations with
        configurable multi-page pagination, paper geometry (A4, Letter, Notebook, Continuous),
        and dynamic line gaps:
        1. Multi-Page Pagination & Page Breaking (based on paper size, letter size, and line gap)
        2. Contextual Alternate Glyphs (prevents identical consecutive letter repetition)
        3. Letter Spacing Magnitude (high-magnitude control to expand or lower letter spacing)
        4. Word Spacing Magnitude (controls clean gap between distinct words so words don't run into each other)
        5. Stroke Collision Guard (prevents ugly stroke overlap crashes while allowing natural cursive contact)
        6. Intra-Word Letter Grouping & Tightening (eliminates isolated letters like 'a', uniting words)
        7. Organic Letter Clustering & Proximity Dynamics (notebook-style tight kerning)
        8. Natural Baseline Drift (organic writing wave)
        9. Organic Angle Jitter (micro-rotations per letter)
        10. Stroke Pressure Modulation (thickness dynamics)
        """
        from font_engine import PAPER_STYLES, PAPER_FORMATS
        fmt = PAPER_FORMATS.get(paper_format, PAPER_FORMATS['a4'])
        paper_info = PAPER_STYLES.get(paper_style, PAPER_STYLES['lined'])
        bg_hex = "#{:02x}{:02x}{:02x}".format(*paper_info['bg'])
        fg_hex = "#{:02x}{:02x}{:02x}".format(*(text_color if text_color else paper_info['text']))

        page_w = fmt['width']
        margin_left = fmt['margin_left']
        margin_right = fmt['margin_right']
        margin_top = fmt['margin_top']
        margin_bottom = fmt['margin_bottom']
        rule_margin_x = fmt['rule_margin_x']
        has_header = fmt.get('has_header', True)

        scale = font_size / float(self.font_em)
        line_height = max(22, int(round(font_size * float(line_gap))))
        space_width = max(14, int(font_size * 0.60 * max(0.3, word_spacing)))
        max_content_x = page_w - margin_right

        # 1. Pre-wrap text into lines of words respecting margin boundaries
        paragraphs = text.split('\n')
        wrapped_lines = []
        for p in paragraphs:
            raw_words = p.split(' ')
            cur_line = []
            cur_w = margin_left
            for w in raw_words:
                if not w:
                    continue
                w_adv = 0
                for c in w:
                    g = glyph_dict.get(c)
                    c_adv = g.get('adv_x', 350) * scale if g else font_size * 0.35
                    w_adv += c_adv + letter_spacing
                if cur_line and (cur_w + space_width + w_adv > max_content_x):
                    wrapped_lines.append(cur_line)
                    cur_line = [w]
                    cur_w = margin_left + w_adv
                else:
                    if cur_line:
                        cur_w += space_width
                    cur_line.append(w)
                    cur_w += w_adv
            wrapped_lines.append(cur_line)

        # 2. Page partition calculation
        is_continuous = (fmt['height'] is None)
        if is_continuous:
            lines_per_page = 999999
            page_h = max(380, margin_top + max(1, len(wrapped_lines)) * line_height + margin_bottom + 40)
        else:
            page_h = fmt['height']
            printable_h = page_h - margin_top - margin_bottom
            lines_per_page = max(1, printable_h // line_height)

        pages_lines = []
        if is_continuous:
            pages_lines = [wrapped_lines]
        else:
            curr_page_lines = []
            for line_item in wrapped_lines:
                if len(curr_page_lines) >= lines_per_page:
                    pages_lines.append(curr_page_lines)
                    curr_page_lines = [line_item]
                else:
                    curr_page_lines.append(line_item)
            if curr_page_lines or not pages_lines:
                pages_lines.append(curr_page_lines)

        total_pages = len(pages_lines)

        pages_svg = []
        variation_log = []
        char_history = {}
        char_global_idx = 0

        # 3. Render each page
        for page_idx, lines_for_page in enumerate(pages_lines):
            page_paths = []
            page_bg_elements = []

            # Background ruled lines
            if paper_info['type'] == 'lined':
                y_line = margin_top + line_height
                max_rule_y = (page_h - 20) if is_continuous else (page_h - margin_bottom)
                while y_line <= max_rule_y:
                    page_bg_elements.append(
                        f'<line x1="{margin_left - 20}" y1="{y_line}" x2="{page_w - margin_right + 20}" y2="{y_line}" stroke="#d7e4f5" stroke-width="1" />'
                    )
                    y_line += line_height
                # Vertical red margin rule
                page_bg_elements.append(
                    f'<line x1="{rule_margin_x}" y1="15" x2="{rule_margin_x}" y2="{page_h - 15}" stroke="#f0b4b4" stroke-width="2" />'
                )
                if has_header and not is_continuous:
                    page_bg_elements.append(
                        f'<rect x="{page_w - 210}" y="22" width="165" height="32" rx="4" fill="none" stroke="#cbd5e1" stroke-width="1" />'
                        f'<text x="{page_w - 200}" y="42" font-family="Helvetica, Arial, sans-serif" font-size="12" fill="#94a3b8">Date: ___/___/___</text>'
                    )

            # Footer Page number
            if not is_continuous and total_pages > 1:
                page_bg_elements.append(
                    f'<text x="{page_w / 2:.1f}" y="{page_h - 25}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="12" fill="#94a3b8">Page {page_idx + 1} of {total_pages}</text>'
                )

            # Render text lines for this page
            cur_y = margin_top + 10
            for line_words in lines_for_page:
                cur_x = margin_left
                for word_idx, word in enumerate(line_words):
                    if word_idx > 0:
                        cur_x += space_width
                    word_len = len(word)
                    for letter_idx, char in enumerate(word):
                        char_global_idx += 1
                        glyph = glyph_dict.get(char)
                        if not glyph:
                            cur_x += int(font_size * 0.35)
                            continue
                        variants = glyph.get('variants', [])
                        if not variants:
                            variants = [{'id': 'A', 'svg_path': glyph.get('svg_path', ''), 'adv_x': glyph.get('adv_x', 350)}]

                        if enable_alternates and len(variants) > 1:
                            last_idx = char_history.get(char, -1)
                            avail_indices = [idx for idx in range(len(variants)) if idx != last_idx]
                            chosen_idx = random.choice(avail_indices) if avail_indices else 0
                            char_history[char] = chosen_idx
                        else:
                            chosen_idx = 0

                        selected_variant = variants[chosen_idx]
                        var_id = selected_variant.get('id', 'A')
                        raw_adv = selected_variant.get('adv_x', 350) * scale
                        ink_width = selected_variant.get('width', 300) * scale

                        # Advance with letter spacing
                        adv = raw_adv + letter_spacing

                        # Intra-word grouping
                        if enable_word_grouping and word_len > 1:
                            group_tight = 0.04 + 0.08 * word_grouping_tightness
                            adv -= (raw_adv * group_tight)

                        # Digraph clustering
                        cluster_offset = 0.0
                        if enable_letter_clustering and word_len > 1 and letter_idx > 0:
                            prev_char = word[letter_idx - 1].lower()
                            curr_char = char.lower()
                            pair = prev_char + curr_char
                            if pair in TIGHT_CLUSTERS or prev_char == 'a' or curr_char == 'a':
                                pull_amount = 1.5 * clustering_intensity
                                adv -= pull_amount
                                cluster_offset = -pull_amount

                        # Collision guard
                        if prevent_collision and letter_spacing >= -4.0:
                            min_adv = max(ink_width * 0.82, 3.0)
                            adv = max(adv, min_adv + letter_spacing * 0.25)
                        else:
                            adv = max(adv, 2.0)

                        adv = int(round(adv))

                        # Baseline jitter
                        baseline_offset = 0.0
                        if enable_baseline_jitter:
                            wave = math.sin(char_global_idx * 0.45) * 1.6
                            jitter = random.uniform(-1.0, 1.0)
                            baseline_offset = wave + jitter

                        # Angle jitter
                        rot_angle_deg = 0.0
                        if enable_angle_jitter:
                            rot_angle_deg = random.uniform(-2.0, 2.0)

                        # Stroke pressure
                        stroke_width_val = 0.5
                        if enable_pressure_dynamics:
                            stroke_width_val = round(0.4 + 0.3 * (math.sin(char_global_idx * 0.6) + 1.0) / 2.0, 2)

                        pos_x = cur_x
                        pos_y = cur_y + baseline_offset
                        path_d = selected_variant.get('svg_path', '')
                        if path_d:
                            transform_str = f"translate({pos_x:.1f}, {pos_y:.1f})"
                            if rot_angle_deg != 0.0:
                                center_x = (adv / 2.0)
                                center_y = (font_size / 2.0)
                                transform_str += f" rotate({rot_angle_deg:.2f}, {center_x:.1f}, {center_y:.1f})"
                            transform_str += f" scale({scale:.4f})"

                            page_paths.append(
                                f'<path d="{path_d}" transform="{transform_str}" '
                                f'fill="{fg_hex}" stroke="{fg_hex}" stroke-width="{stroke_width_val}" />'
                            )

                            variation_log.append({
                                'char': char,
                                'variant': var_id,
                                'page_idx': page_idx + 1,
                                'adv': adv,
                                'cluster_pull': round(cluster_offset, 1),
                                'baseline_shift': round(baseline_offset, 1),
                                'angle_jitter': round(rot_angle_deg, 1),
                                'stroke_weight': stroke_width_val
                            })

                        cur_x += adv

                cur_y += line_height

            single_page_svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {page_w} {page_h}" width="{page_w}" height="{page_h}">
  <rect width="100%" height="100%" fill="{bg_hex}" rx="8" />
  {"".join(page_bg_elements)}
  {"".join(page_paths)}
</svg>'''
            pages_svg.append(single_page_svg)

        # 4. Multi-page stacked presentation canvas with page break dividers
        page_gap = 32
        total_canvas_h = total_pages * page_h + (total_pages - 1) * page_gap
        combined_parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {page_w} {total_canvas_h}" width="{page_w}" height="{total_canvas_h}">',
            f'<defs><filter id="page-shadow" x="-5%" y="-2%" width="110%" height="106%"><feDropShadow dx="0" dy="4" stdDeviation="6" flood-opacity="0.12"/></filter></defs>'
        ]
        for p_idx, p_svg in enumerate(pages_svg):
            y_offset = p_idx * (page_h + page_gap)
            inner_content = p_svg.split('>', 1)[1].rsplit('</svg>', 1)[0]
            combined_parts.append(
                f'<g id="page-{p_idx+1}" transform="translate(0, {y_offset})" filter="url(#page-shadow)">'
                f'{inner_content}'
                f'</g>'
            )
            if total_pages > 1 and p_idx < total_pages - 1:
                divider_y = y_offset + page_h + 18
                combined_parts.append(
                    f'<text x="{page_w / 2:.1f}" y="{divider_y}" text-anchor="middle" font-family="Helvetica, Arial, sans-serif" font-size="11" font-weight="bold" fill="#64748b">--- PAGE BREAK (Page {p_idx+1} / Page {p_idx+2}) ---</text>'
                )

        combined_parts.append('</svg>')
        combined_rendered_svg = "\n".join(combined_parts)

        page_meta = {
            'format_id': fmt['id'],
            'format_name': fmt['name'],
            'page_width': page_w,
            'page_height': page_h,
            'total_pages': total_pages,
            'lines_per_page': lines_per_page,
            'line_height': line_height,
            'font_size': font_size,
            'line_gap': line_gap
        }

        return PaginatedRenderResult(combined_rendered_svg, variation_log, pages_svg, total_pages, page_meta)
