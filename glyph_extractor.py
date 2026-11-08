"""
Handwriting Vector Glyph Extractor & Style Profile Learner.
Extracts clean vector contours from user-drawn or uploaded handwritten letters,
normalizes them to standard 1000-unit font em-square coordinates,
and learns the writer's physical handwriting style (slant, stroke width, aspect ratio).
"""

import cv2
import numpy as np


# Standard typography classifications for baseline positioning
DESCENDER_CHARS = set('gjpqy')
ASCENDER_CHARS = set('bdfhklßt1234567890ABCDEFGHIJKLMNOPQRSTUVWXYZ')
SHORT_LOWERCASE = set('aceimnorsuvwxz')


class GlyphExtractor:
    def __init__(self, font_em=1000):
        self.font_em = font_em
        # Typography metrics within 1000x1000 em-square
        self.baseline_y = 800      # 0 in font coords (y goes up in standard fonts; in SVG/screen y goes down)
        self.cap_height_y = 200    # Height = 600
        self.x_height_y = 440      # Height = 360
        self.descender_y = 950     # Drop = 150 below baseline

    def extract_glyphs_and_profile(self, segmented_chars):
        """
        Takes classified SegmentedChar objects, extracts vector glyphs,
        and computes the writer's handwriting profile.
        """
        sampled_glyphs = {}
        widths = []
        heights = []
        stroke_widths = []
        slants = []

        for item in segmented_chars:
            char = getattr(item, 'predicted_char', None)
            if not char:
                continue

            # Don't overwrite if we already have this char with higher confidence
            existing = sampled_glyphs.get(char)
            if existing and existing.get('confidence', 0) > item.confidence:
                continue

            # Extract binary stroke mask
            norm_crop = item.img_28x28
            binary = (norm_crop * 255).astype(np.uint8)
            _, thresh = cv2.threshold(binary, 35, 255, cv2.THRESH_BINARY)

            # Analyze stroke characteristics
            w_stroke = self._estimate_stroke_width(thresh)
            slant_ang = self._estimate_slant(thresh)
            x_box, y_box, w_box, h_box = item.bbox

            stroke_widths.append(w_stroke)
            slants.append(slant_ang)
            widths.append(w_box)
            heights.append(h_box)

            # Extract smoothed vector contours
            svg_path, adv_x, min_x, max_x, min_y, max_y = self._vectorize_character(
                thresh, char, case_hint=item.case_hint
            )

            # Generate font-standard glyph path
            font_path = self._vectorize_to_font_coords(thresh, char, case_hint=item.case_hint)

            sampled_glyphs[char] = {
                'char': char,
                'svg_path': svg_path,
                'font_path': font_path,
                'adv_x': adv_x,
                'width': int(max_x - min_x),
                'height': int(max_y - min_y),
                'confidence': float(item.confidence),
                'bbox': list(item.bbox),
                'crop_b64': getattr(item, 'crop_b64', None),
                'is_sampled': True
            }

        # Compute Writer Style Profile
        profile = {
            'median_stroke_width': float(np.median(stroke_widths)) if stroke_widths else 3.0,
            'median_slant_deg': float(np.median(slants)) if slants else 0.0,
            'avg_aspect_ratio': float(np.mean(widths) / max(1, np.mean(heights))) if heights else 0.65,
            'num_sampled': len(sampled_glyphs),
            'sampled_chars': list(sampled_glyphs.keys())
        }

        return sampled_glyphs, profile

    def extract_from_letter_images(self, letter_images_dict):
        """
        Extracts vector glyphs directly from a dictionary of user-sampled letters:
        { 'A': binary_or_gray_img, 'B': ... }
        """
        sampled_glyphs = {}
        widths = []
        heights = []
        stroke_widths = []
        slants = []

        for char, img_np in letter_images_dict.items():
            if img_np is None or img_np.size == 0:
                continue

            # Ensure binary with white strokes on black background
            if len(img_np.shape) == 3:
                gray = cv2.cvtColor(img_np, cv2.COLOR_BGR2GRAY)
            else:
                gray = img_np.copy()

            # Determine background light vs dark
            if np.mean(gray) > 127:
                # White background -> invert so ink is white
                _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
            else:
                _, thresh = cv2.threshold(gray, 40, 255, cv2.THRESH_BINARY)

            # Clean noise
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue

            all_pts = np.vstack(contours)
            x_box, y_box, w_box, h_box = cv2.boundingRect(all_pts)
            if w_box < 3 or h_box < 3:
                continue

            cropped_stroke = thresh[y_box:y_box+h_box, x_box:x_box+w_box]

            w_stroke = self._estimate_stroke_width(cropped_stroke)
            slant_ang = self._estimate_slant(cropped_stroke)

            stroke_widths.append(w_stroke)
            slants.append(slant_ang)
            widths.append(w_box)
            heights.append(h_box)

            svg_path, adv_x, min_x, max_x, min_y, max_y = self._vectorize_character(
                cropped_stroke, char
            )
            font_path = self._vectorize_to_font_coords(
                cropped_stroke, char
            )

            sampled_glyphs[char] = {
                'char': char,
                'svg_path': svg_path,
                'font_path': font_path,
                'adv_x': adv_x,
                'width': int(max_x - min_x),
                'height': int(max_y - min_y),
                'confidence': 1.0,
                'bbox': [int(x_box), int(y_box), int(w_box), int(h_box)],
                'is_sampled': True
            }

        profile = {
            'median_stroke_width': float(np.median(stroke_widths)) if stroke_widths else 3.0,
            'median_slant_deg': float(np.median(slants)) if slants else 0.0,
            'avg_aspect_ratio': float(np.mean(widths) / max(1, np.mean(heights))) if heights else 0.65,
            'num_sampled': len(sampled_glyphs),
            'sampled_chars': list(sampled_glyphs.keys())
        }

        return sampled_glyphs, profile

    def _estimate_stroke_width(self, binary_img):
        dist = cv2.distanceTransform(binary_img, cv2.DIST_L2, 5)
        non_zero = dist[dist > 0.5]
        if len(non_zero) == 0:
            return 3.0
        return float(np.median(non_zero) * 2.0)

    def _estimate_slant(self, binary_img):
        moments = cv2.moments(binary_img)
        if moments['mu20'] + moments['mu02'] == 0:
            return 0.0
        try:
            theta = 0.5 * np.arctan2(2 * moments['mu11'], moments['mu20'] - moments['mu02'])
            deg = float(np.degrees(theta))
            return max(-35.0, min(35.0, deg))
        except Exception:
            return 0.0

    def _vectorize_character(self, binary_img, char, case_hint=None):
        contours, hierarchy = cv2.findContours(
            binary_img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_TC89_KCOS
        )

        if not contours:
            return "", 500, 0, 500, 0, 500

        all_pts = np.vstack(contours)
        x_min, y_min, w_c, h_c = cv2.boundingRect(all_pts)
        if w_c == 0 or h_c == 0:
            return "", 500, 0, 500, 0, 500

        if char in DESCENDER_CHARS:
            target_top = self.x_height_y
            target_bottom = self.descender_y
        elif char in SHORT_LOWERCASE or (case_hint == 'lower' and char.islower()):
            target_top = self.x_height_y
            target_bottom = self.baseline_y
        else:
            target_top = self.cap_height_y
            target_bottom = self.baseline_y

        target_h = target_bottom - target_top
        scale = target_h / float(h_c)

        # Tight side bearings so letters group naturally within words
        lsb = 10
        adv_x = int(w_c * scale + lsb * 1.4)

        path_parts = []
        for cnt in contours:
            # Scale epsilon to image dimensions
            epsilon = max(0.5, 0.005 * max(w_c, h_c))
            approx = cv2.approxPolyDP(cnt, epsilon, closed=True)
            if len(approx) < 3:
                continue

            for i, pt in enumerate(approx):
                px = pt[0][0]
                py = pt[0][1]

                sx = lsb + (px - x_min) * scale
                sy = target_top + (py - y_min) * scale

                cmd = "M" if i == 0 else "L"
                path_parts.append(f"{cmd} {sx:.1f} {sy:.1f}")
            path_parts.append("Z")

        svg_path = " ".join(path_parts)
        return svg_path, adv_x, lsb, lsb + w_c * scale, target_top, target_bottom

    def _vectorize_to_font_coords(self, binary_img, char, case_hint=None):
        contours, hierarchy = cv2.findContours(
            binary_img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_TC89_KCOS
        )
        if not contours:
            return ""

        all_pts = np.vstack(contours)
        x_min, y_min, w_c, h_c = cv2.boundingRect(all_pts)
        if w_c == 0 or h_c == 0:
            return ""

        if char in DESCENDER_CHARS:
            font_baseline = 350
            font_top = 700
        elif char in SHORT_LOWERCASE:
            font_baseline = 200
            font_top = 560
        else:
            font_baseline = 200
            font_top = 850

        target_h = font_top - font_baseline
        scale = target_h / float(h_c)
        lsb = 10

        path_parts = []
        for cnt in contours:
            epsilon = max(0.5, 0.005 * max(w_c, h_c))
            approx = cv2.approxPolyDP(cnt, epsilon, closed=True)
            if len(approx) < 3:
                continue
            for i, pt in enumerate(approx):
                px = pt[0][0]
                py = pt[0][1]
                fx = lsb + (px - x_min) * scale
                fy = font_baseline + (h_c - (py - y_min)) * scale
                cmd = "M" if i == 0 else "L"
                path_parts.append(f"{cmd} {fx:.0f} {fy:.0f}")
            path_parts.append("Z")

        return " ".join(path_parts)
