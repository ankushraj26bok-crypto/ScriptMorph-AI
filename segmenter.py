"""
Intelligent Handwriting Document & Character Segmentation Engine.
Handles line extraction, word spacing detection, diacritic/dot merging (i, j),
and standard 28x28 stroke-centered normalization.
"""

import cv2
import numpy as np


class SegmentedChar:
    def __init__(self, img_28x28, bbox, line_idx, word_idx, is_space_after=False, case_hint=None, original_crop=None):
        self.img_28x28 = img_28x28  # Normalized 28x28 (float32, [0, 1], white on black)
        self.bbox = bbox            # (x, y, w, h)
        self.line_idx = line_idx
        self.word_idx = word_idx
        self.is_space_after = is_space_after
        self.case_hint = case_hint  # 'upper', 'lower', or None
        self.original_crop = original_crop  # Original RGB/grayscale crop


class HandwritingSegmenter:
    def __init__(self, min_char_area=15, min_char_dim=4):
        self.min_char_area = min_char_area
        self.min_char_dim = min_char_dim

    def preprocess_image(self, img):
        """
        Converts input image to binary (white strokes on black background).
        Handles RGBA, RGB, grayscale, inverted backgrounds, and noise.
        """
        # Handle RGBA with transparency
        if len(img.shape) == 3 and img.shape[2] == 4:
            alpha = img[:, :, 3]
            rgb = img[:, :, :3]
            # Replace transparent pixels with white
            white_bg = np.ones_like(rgb) * 255
            mask = alpha[:, :, np.newaxis] / 255.0
            blended = (rgb * mask + white_bg * (1.0 - mask)).astype(np.uint8)
            gray = cv2.cvtColor(blended, cv2.COLOR_BGR2GRAY)
        elif len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()

        # Denoise slightly
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)

        # Determine if background is light or dark
        # Sample image borders
        h, w = gray.shape
        border_pixels = np.concatenate([
            gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]
        ])
        is_light_bg = np.median(border_pixels) > 127

        if is_light_bg:
            # Dark ink on white paper -> Invert so ink is white (foreground)
            thresh = cv2.adaptiveThreshold(
                blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV, 25, 10
            )
        else:
            # White ink on dark background (e.g. tablet canvas)
            _, thresh = cv2.threshold(blurred, 40, 255, cv2.THRESH_BINARY)

        # Morphological opening/closing to clean noise and bridge micro-breaks in pen strokes
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        clean_thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        return clean_thresh, gray

    def segment(self, img):
        """
        Full segmentation pipeline:
        1. Binarize & clean
        2. Detect connected components
        3. Merge vertically split glyphs (dots on i, j, accents)
        4. Group into lines
        5. Group into words & detect spaces
        6. Extract and center each character into 28x28 normalized tensor
        """
        binary, gray = self.preprocess_image(img)
        h_img, w_img = binary.shape

        # Find connected components / contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        raw_boxes = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            x, y, w, h = cv2.boundingRect(cnt)
            if area >= self.min_char_area and w >= self.min_char_dim and h >= self.min_char_dim:
                raw_boxes.append((x, y, w, h))

        if not raw_boxes:
            return [], binary

        # Merge vertically overlapping parts (dots of 'i'/'j', colon parts, exclamation mark)
        merged_boxes = self._merge_subglyphs(raw_boxes)

        # Cluster boxes into lines
        lines = self._cluster_into_lines(merged_boxes)

        # Process each line: sort left-to-right, detect spaces, normalize characters
        segmented_chars = []
        for line_idx, line_boxes in enumerate(lines):
            line_boxes = sorted(line_boxes, key=lambda b: b[0])  # Sort by x coordinate
            if not line_boxes:
                continue

            # Calculate line statistics
            line_heights = [b[3] for b in line_boxes]
            line_widths = [b[2] for b in line_boxes]
            avg_height = np.median(line_heights)
            avg_width = np.median(line_widths)

            # Calculate inter-box gaps to identify spaces
            gaps = []
            for i in range(len(line_boxes) - 1):
                b1 = line_boxes[i]
                b2 = line_boxes[i + 1]
                gap = b2[0] - (b1[0] + b1[2])
                gaps.append(max(0, gap))

            # Space threshold: typically gap >= 0.6 * avg_width
            space_thresh = max(avg_width * 0.55, 12)

            word_idx = 0
            for i, box in enumerate(line_boxes):
                x, y, w, h = box
                is_space_after = False
                if i < len(gaps) and gaps[i] >= space_thresh:
                    is_space_after = True

                # Determine case hint from relative height
                case_hint = None
                if h >= avg_height * 0.85:
                    case_hint = 'upper'
                elif h <= avg_height * 0.65:
                    case_hint = 'lower'

                # Extract and center into 28x28
                char_crop = binary[y:y+h, x:x+w]
                orig_crop = gray[y:y+h, x:x+w]
                norm_28x28 = self._normalize_character(char_crop)

                seg_char = SegmentedChar(
                    img_28x28=norm_28x28,
                    bbox=(int(x), int(y), int(w), int(h)),
                    line_idx=line_idx,
                    word_idx=word_idx,
                    is_space_after=is_space_after,
                    case_hint=case_hint,
                    original_crop=orig_crop
                )
                segmented_chars.append(seg_char)

                if is_space_after:
                    word_idx += 1

        return segmented_chars, binary

    def _merge_subglyphs(self, boxes):
        """
        Merges disconnected dots/accents (e.g. dot above 'i' or 'j', or colon dots)
        into their parent letter bounding box.
        """
        if len(boxes) <= 1:
            return boxes

        # Sort primarily by x, then by y
        boxes = sorted(boxes, key=lambda b: (b[0], b[1]))
        merged = []
        used = [False] * len(boxes)

        for i in range(len(boxes)):
            if used[i]:
                continue
            x1, y1, w1, h1 = boxes[i]
            cur_x1, cur_y1, cur_x2, cur_y2 = x1, y1, x1 + w1, y1 + h1

            for j in range(len(boxes)):
                if i == j or used[j]:
                    continue
                x2, y2, w2, h2 = boxes[j]

                # Check horizontal overlap
                h_overlap = max(0, min(cur_x2, x2 + w2) - max(cur_x1, x2))
                min_w = min(cur_x2 - cur_x1, w2)

                # Vertical distance
                v_dist = min(abs(y2 - cur_y2), abs(cur_y1 - (y2 + h2)))

                # If horizontally aligned (like a dot above stem) and vertical gap is small
                if (h_overlap >= min_w * 0.4 or abs((x2 + w2/2) - (cur_x1 + (cur_x2 - cur_x1)/2)) < max(w1, w2) * 0.7) and v_dist < max(h1, h2) * 0.9:
                    # Merge boxes
                    cur_x1 = min(cur_x1, x2)
                    cur_y1 = min(cur_y1, y2)
                    cur_x2 = max(cur_x2, x2 + w2)
                    cur_y2 = max(cur_y2, y2 + h2)
                    used[j] = True

            merged.append((cur_x1, cur_y1, cur_x2 - cur_x1, cur_y2 - cur_y1))
            used[i] = True

        return merged

    def _cluster_into_lines(self, boxes):
        """
        Clusters bounding boxes into horizontal text lines.
        """
        if not boxes:
            return []

        # Sort by vertical center: y + h/2
        boxes_with_center = sorted(boxes, key=lambda b: b[1] + b[3] / 2)
        lines = []
        current_line = [boxes_with_center[0]]

        for box in boxes_with_center[1:]:
            prev_boxes = current_line
            # Median vertical center and height of current line
            centers = [b[1] + b[3] / 2 for b in prev_boxes]
            heights = [b[3] for b in prev_boxes]
            med_center = np.median(centers)
            med_height = np.median(heights)

            box_center = box[1] + box[3] / 2

            # Check if this box belongs to the same line
            if abs(box_center - med_center) < med_height * 0.65:
                current_line.append(box)
            else:
                lines.append(current_line)
                current_line = [box]

        if current_line:
            lines.append(current_line)

        # Sort lines from top to bottom
        lines = sorted(lines, key=lambda line: np.median([b[1] for b in line]))
        return lines

    def _normalize_character(self, char_crop, target_size=28, padding=4):
        """
        Resizes character to target_size x target_size (e.g. 28x28) preserving aspect ratio,
        and centers by center-of-mass (matching standard EMNIST/MNIST preprocessing).
        """
        h, w = char_crop.shape
        if h == 0 or w == 0:
            return np.zeros((target_size, target_size), dtype=np.float32)

        inner_size = target_size - 2 * padding  # typically 20x20

        # Scale maintaining aspect ratio
        scale = inner_size / max(h, w)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))

        resized = cv2.resize(char_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # Place into blank target_size x target_size canvas
        canvas = np.zeros((target_size, target_size), dtype=np.uint8)
        y_offset = (target_size - new_h) // 2
        x_offset = (target_size - new_w) // 2
        canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

        # Center of mass adjustment
        moments = cv2.moments(canvas)
        if moments['m00'] > 0:
            cx = moments['m10'] / moments['m00']
            cy = moments['m01'] / moments['m00']
            shift_x = int(round(target_size / 2.0 - cx))
            shift_y = int(round(target_size / 2.0 - cy))

            # Limit shift to avoid pushing strokes outside canvas
            shift_x = max(-padding, min(padding, shift_x))
            shift_y = max(-padding, min(padding, shift_y))

            M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
            canvas = cv2.warpAffine(canvas, M, (target_size, target_size), flags=cv2.INTER_LINEAR)

        # Normalize to float32 [0.0, 1.0]
        norm = canvas.astype(np.float32) / 255.0
        return norm
