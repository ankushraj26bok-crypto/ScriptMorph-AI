"""
ScriptMorph AI - Batch Alphabet Page & Template Scanner
Extracts, segments, and classifies individual character glyphs (A-Z, a-z, 0-9)
from a scanned page or photo of handwriting written out in a structured grid or sequence.
"""

import os
import cv2
import numpy as np
import base64
from PIL import Image
import io

UPPERCASE = [chr(c) for c in range(ord('A'), ord('Z') + 1)]
LOWERCASE = [chr(c) for c in range(ord('a'), ord('z') + 1)]
DIGITS = [str(d) for d in range(10)]
ALL_62_CLASSES = UPPERCASE + LOWERCASE + DIGITS


class AlphabetPageScanner:
    def __init__(self, segmenter=None, classifier=None):
        self.segmenter = segmenter
        self.classifier = classifier

    def generate_printable_template_svg(self, page_width=1200, page_height=1600):
        """
        Generates a high-resolution, printable W3C SVG Alphabet Sampling Sheet
        with 62 clearly marked boxes organized in standard order:
        Row 1-4: Uppercase A-Z (7 per row)
        Row 5-8: Lowercase a-z (7 per row)
        Row 9-10: Digits 0-9 (5 per row)
        """
        cols = 7
        margin_x = 70
        margin_y = 90
        box_gap = 16
        
        # Available area
        content_w = page_width - margin_x * 2
        box_w = int((content_w - (cols - 1) * box_gap) / cols)
        box_h = int(box_w * 1.12)
        
        svg_parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {page_width} {page_height}" width="{page_width}" height="{page_height}">',
            f'<rect width="100%" height="100%" fill="#ffffff" />',
            # Header
            f'<text x="{margin_x}" y="50" font-family="Helvetica, Arial, sans-serif" font-size="24" font-weight="bold" fill="#1e293b">ScriptMorph AI - Handwriting Alphabet Sampling Sheet</text>',
            f'<text x="{margin_x}" y="74" font-family="Helvetica, Arial, sans-serif" font-size="14" fill="#64748b">Write each character clearly inside its designated box using a dark ballpoint or gel pen. Then photograph or scan this sheet.</text>'
        ]

        def render_section(chars, start_row, section_title):
            row = start_row
            col = 0
            # Section label
            svg_parts.append(
                f'<text x="{margin_x}" y="{margin_y + row * (box_h + box_gap) - 8}" font-family="Helvetica, Arial, sans-serif" font-size="13" font-weight="bold" fill="#3b82f6">{section_title}</text>'
            )
            for ch in chars:
                bx = margin_x + col * (box_w + box_gap)
                by = margin_y + row * (box_h + box_gap)
                
                # Box background & dashed border
                svg_parts.append(
                    f'<rect x="{bx}" y="{by}" width="{box_w}" height="{box_h}" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5" stroke-dasharray="4,4" />'
                )
                # Baseline guide line
                baseline_y = by + int(box_h * 0.78)
                x_height_y = by + int(box_h * 0.52)
                svg_parts.append(
                    f'<line x1="{bx + 8}" y1="{baseline_y}" x2="{bx + box_w - 8}" y2="{baseline_y}" stroke="#e2e8f0" stroke-width="1" />'
                )
                svg_parts.append(
                    f'<line x1="{bx + 8}" y1="{x_height_y}" x2="{bx + box_w - 8}" y2="{x_height_y}" stroke="#f1f5f9" stroke-width="1" stroke-dasharray="2,2" />'
                )
                # Character watermark hint
                svg_parts.append(
                    f'<text x="{bx + 8}" y="{by + 20}" font-family="Helvetica, Arial, sans-serif" font-size="13" font-weight="bold" fill="#94a3b8">{ch}</text>'
                )
                
                col += 1
                if col >= cols:
                    col = 0
                    row += 1
            if col != 0:
                row += 1
            return row + 0.5

        next_r = render_section(UPPERCASE, 0.4, "UPPERCASE LETTERS (A-Z)")
        next_r = render_section(LOWERCASE, next_r, "LOWERCASE LETTERS (a-z)")
        render_section(DIGITS, next_r, "NUMERALS (0-9)")

        svg_parts.append('</svg>')
        return "\n".join(svg_parts)

    def scan_alphabet_page(self, img_input):
        """
        Scans an uploaded image of an alphabet sampling sheet or handwritten letter page.
        Identifies and crops each letter (A-Z, a-z, 0-9), returning a dictionary:
        {
           'success': True,
           'letters': { 'A': crop_b64, 'B': ... },
           'num_detected': 59,
           'total_needed': 62,
           'detected_details': [ { 'char': 'A', 'confidence': 0.98, 'crop_b64': ... }, ... ]
        }
        """
        img_np = self._load_image_as_numpy(img_input)
        if img_np is None or img_np.size == 0:
            return {'success': False, 'error': 'Could not decode image.'}

        # 1. Try detecting grid boxes first (if using template sheet)
        grid_letters = self._detect_template_grid_boxes(img_np)
        if len(grid_letters) >= 20:
            # Successfully extracted via grid layout
            return self._build_scan_response(grid_letters)

        # 2. Freeform / Non-grid page segmentation & OCR classification
        return self._detect_freeform_page(img_np)

    def _detect_template_grid_boxes(self, img_np):
        """
        Detects rectangular sampling boxes on the sheet organized in standard rows.
        """
        gray = cv2.cvtColor(img_np, cv2.COLOR_BGR2GRAY) if len(img_np.shape) == 3 else img_np.copy()
        h_orig, w_orig = gray.shape

        # Adaptive threshold to detect box outlines
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 4)

        contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        boxes = []
        # Expected box area relative to image
        min_box_area = (w_orig * h_orig) * 0.0004
        max_box_area = (w_orig * h_orig) * 0.04

        for cnt in contours:
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) == 4 or cv2.isContourConvex(approx):
                x, y, w, h = cv2.boundingRect(cnt)
                area = w * h
                aspect = float(w) / max(1, h)
                if min_box_area < area < max_box_area and 0.65 <= aspect <= 1.35:
                    boxes.append((x, y, w, h))

        if len(boxes) < 20:
            return {}

        # Non-maximum suppression / deduplicate overlapping boxes
        boxes = self._nms_boxes(boxes)
        if len(boxes) < 20:
            return {}

        # Sort boxes in reading order: top-to-bottom, left-to-right
        boxes = self._sort_boxes_reading_order(boxes)

        detected = {}
        for idx, (bx, by, bw, bh) in enumerate(boxes):
            if idx >= len(ALL_62_CLASSES):
                break
            expected_char = ALL_62_CLASSES[idx]
            
            # Crop inside the box margin (excluding box border)
            pad_x = int(bw * 0.12)
            pad_y = int(bh * 0.12)
            crop = gray[by + pad_y : by + bh - pad_y, bx + pad_x : bx + bw - pad_x]
            if crop.size == 0:
                continue

            # Check if there is actual ink written in the box
            _, crop_bin = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            ink_pixels = cv2.countNonZero(crop_bin)
            if ink_pixels > (crop.size * 0.015):
                crop_b64 = self._encode_image_b64(crop)
                detected[expected_char] = {
                    'char': expected_char,
                    'crop_b64': crop_b64,
                    'confidence': 0.95,
                    'is_grid': True
                }

        return detected

    def _detect_freeform_page(self, img_np):
        """
        Segments all characters on a freeform handwritten sheet,
        classifies them with FastNumPyClassifier, and maps them to A-Z, a-z, 0-9.
        """
        if not self.segmenter or not self.classifier:
            return {'success': False, 'error': 'Segmenter or classifier not initialized.'}

        segmented_items, _ = self.segmenter.segment(img_np)
        if not segmented_items:
            return {'success': False, 'error': 'No handwriting detected on the scanned page.'}

        detected_map = {}
        # Sort items by line, then x coordinate
        sorted_items = sorted(segmented_items, key=lambda it: (it.line_idx, it.bbox[0]))
        total_items = len(sorted_items)

        for idx, item in enumerate(sorted_items):
            # Positional hint: early lines are uppercase, middle are lowercase, bottom are digits
            rel_pos = idx / float(max(1, total_items))
            if rel_pos < 0.42:
                case_hint = 'upper'
            elif rel_pos < 0.85:
                case_hint = 'lower'
            else:
                case_hint = 'digit' if rel_pos > 0.88 else None

            char, conf, top3 = self.classifier.predict(item.img_28x28, case_hint=case_hint)
            
            # Clean crop
            crop_uint8 = (item.img_28x28 * 255).astype(np.uint8)
            crop_b64 = self._encode_image_b64(crop_uint8)

            # If not yet detected or higher confidence, record
            if char not in detected_map or conf > detected_map[char]['confidence']:
                detected_map[char] = {
                    'char': char,
                    'confidence': round(float(conf), 4),
                    'crop_b64': crop_b64,
                    'top3': top3,
                    'is_grid': False
                }

        return self._build_scan_response(detected_map)

    def _build_scan_response(self, detected_dict):
        letters_payload = {}
        details = []

        for ch in ALL_62_CLASSES:
            if ch in detected_dict:
                entry = detected_dict[ch]
                letters_payload[ch] = entry['crop_b64']
                details.append({
                    'char': ch,
                    'confidence': entry.get('confidence', 0.9),
                    'crop_b64': entry['crop_b64'],
                    'detected': True
                })
            else:
                details.append({
                    'char': ch,
                    'confidence': 0.0,
                    'crop_b64': None,
                    'detected': False
                })

        return {
            'success': True,
            'letters': letters_payload,
            'num_detected': len(letters_payload),
            'total_needed': 62,
            'detected_details': details
        }

    def _nms_boxes(self, boxes, overlap_thresh=0.3):
        if not boxes:
            return []
        boxes_arr = np.array([[b[0], b[1], b[0] + b[2], b[1] + b[3]] for b in boxes])
        x1 = boxes_arr[:, 0]
        y1 = boxes_arr[:, 1]
        x2 = boxes_arr[:, 2]
        y2 = boxes_arr[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = y1.argsort()

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(boxes[i])
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)

            inds = np.where(ovr <= overlap_thresh)[0]
            order = order[inds + 1]

        return keep

    def _sort_boxes_reading_order(self, boxes):
        if not boxes:
            return []
        # Cluster into rows by Y coordinate
        boxes_sorted_y = sorted(boxes, key=lambda b: b[1])
        median_h = np.median([b[3] for b in boxes])
        row_thresh = median_h * 0.55

        rows = []
        curr_row = [boxes_sorted_y[0]]

        for b in boxes_sorted_y[1:]:
            if abs(b[1] - curr_row[0][1]) < row_thresh:
                curr_row.append(b)
            else:
                rows.append(sorted(curr_row, key=lambda item: item[0]))
                curr_row = [b]
        if curr_row:
            rows.append(sorted(curr_row, key=lambda item: item[0]))

        flat = []
        for r in rows:
            flat.extend(r)
        return flat

    def _encode_image_b64(self, img_np):
        _, buf = cv2.imencode('.png', img_np)
        return f"data:image/png;base64,{base64.b64encode(buf).decode('utf-8')}"

    def _load_image_as_numpy(self, img_input):
        if isinstance(img_input, np.ndarray):
            return img_input
        if isinstance(img_input, Image.Image):
            return np.array(img_input.convert('RGB'))
        if isinstance(img_input, str):
            if img_input.startswith('data:image'):
                header, encoded = img_input.split(',', 1)
                img_bytes = base64.b64decode(encoded)
                nparr = np.frombuffer(img_bytes, np.uint8)
                return cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
            elif os.path.exists(img_input):
                return cv2.imread(img_input, cv2.IMREAD_UNCHANGED)
        return None
