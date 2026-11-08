"""
Unified Handwriting Recognition & Font Creation Pipeline with Stylistic Variations & Font Importer.
Coordinates character sampling, pre-existing font importing, vector glyph extraction,
multi-variant generation, and contextual biological variations rendering.
"""

import os
import io
import base64
import cv2
import numpy as np
from PIL import Image

from model import CharacterClassifier
from segmenter import HandwritingSegmenter
from font_engine import FontConverter
from glyph_extractor import GlyphExtractor
from font_synthesizer import FontSynthesizer
from svg_font_generator import SVGFontGenerator
from custom_font_renderer import CustomFontRenderer
from glyph_variations import GlyphVariationsEngine
from font_importer import FontImporter
from template_scanner import AlphabetPageScanner


class HandwritingToFontPipeline:
    def __init__(self, weights_path=None):
        self.classifier = CharacterClassifier(weights_path=weights_path)
        self.segmenter = HandwritingSegmenter()
        self.font_converter = FontConverter()
        self.glyph_extractor = GlyphExtractor()
        self.font_synthesizer = FontSynthesizer()
        self.svg_font_generator = SVGFontGenerator()
        self.custom_renderer = CustomFontRenderer()
        self.variations_engine = GlyphVariationsEngine()
        self.font_importer = FontImporter()
        self.template_scanner = AlphabetPageScanner(segmenter=self.segmenter, classifier=self.classifier)

        self.active_custom_font = None

    def import_preexisting_font(self, font_source, font_name="ImportedFont",
                                paper_style="lined", font_size=38, text_color=None):
        """
        Imports a pre-existing TrueType (.ttf) or OpenType (.otf) font,
        extracts all 62 alphanumeric glyphs as handwriting, generates
        biological variations (including notebook-style tight letter clustering),
        and compiles it into the active custom font.
        """
        imported = self.font_importer.import_from_font_source(font_source, font_name=font_name)
        compile_res = self.compile_font_from_letter_samples(
            letter_samples_dict=imported['letter_images'],
            font_name=font_name,
            paper_style=paper_style,
            font_size=font_size,
            text_color=text_color
        )
        compile_res['letter_b64'] = imported['letter_b64']
        return compile_res

    def compile_font_from_letter_samples(self, letter_samples_dict, font_name="MyHandwriting",
                                         paper_style="lined", font_size=38, text_color=None):
        """
        Samples each required letter, vectorizes the glyphs, learns handwriting style,
        generates 3 distinct stylistic variants, compiles SVG font, and builds showcase.
        """
        if not letter_samples_dict:
            raise ValueError("No letter samples provided to compile.")

        decoded_images = {}
        for char, raw_val in letter_samples_dict.items():
            np_img = self._load_image_as_numpy(raw_val)
            if np_img is not None and np_img.size > 0:
                decoded_images[char] = np_img

        if not decoded_images:
            raise ValueError("Could not decode any of the provided letter samples.")

        # 1. Extract vector glyphs & profile from provided letters
        sampled_glyphs, profile = self.glyph_extractor.extract_from_letter_images(decoded_images)

        # 2. Synthesize remaining alphanumeric characters to complete 62-glyph font
        completed_glyphs = self.font_synthesizer.complete_font_alphabet(sampled_glyphs, profile)

        # 3. Generate Multiple Stylistic Variants (A: Original, B: Casual Slant, C: Expressive)
        varied_glyphs = self.variations_engine.generate_variants_for_glyphs(completed_glyphs, profile)

        # 4. Compile W3C SVG Font File (.svg font)
        svg_font_data = self.svg_font_generator.generate_svg_font_file(
            varied_glyphs, font_name=font_name
        )

        # 5. Generate Font Specimen Sheet Poster
        specimen_svg = self.custom_renderer.render_specimen_sheet(
            varied_glyphs, font_name=font_name, profile=profile
        )

        # 6. Render Default Demonstration Sentence with variations active (including tight clustering)
        sample_preview_text = "Madam rides the Bus by Vallikannan with meticulous planning."
        rendered_svg, var_log = self.variations_engine.render_varied_text_svg(
            text=sample_preview_text,
            glyph_dict=varied_glyphs,
            font_size=font_size,
            paper_style=paper_style,
            text_color=text_color,
            enable_alternates=True,
            enable_letter_clustering=True,
            clustering_intensity=0.75,
            enable_baseline_jitter=True,
            enable_angle_jitter=True,
            enable_pressure_dynamics=True
        )

        self.active_custom_font = {
            'name': font_name,
            'glyphs': varied_glyphs,
            'profile': profile,
            'svg_font': svg_font_data
        }

        variants_showcase = []
        for ch in sorted(sampled_glyphs.keys()):
            if ch in varied_glyphs and 'variants' in varied_glyphs[ch]:
                vars_list = varied_glyphs[ch]['variants']
                variants_showcase.append({
                    'char': ch,
                    'variant_a': vars_list[0].get('svg_path', ''),
                    'variant_b': vars_list[1].get('svg_path', '') if len(vars_list) > 1 else '',
                    'variant_c': vars_list[2].get('svg_path', '') if len(vars_list) > 2 else ''
                })

        return {
            'success': True,
            'font_name': font_name,
            'num_sampled_glyphs': len(sampled_glyphs),
            'total_glyphs': len(varied_glyphs) - (1 if ' ' in varied_glyphs else 0),
            'profile': profile,
            'variants_showcase': variants_showcase[:18],
            'rendered_svg': rendered_svg,
            'specimen_svg': specimen_svg,
            'svg_font_file': svg_font_data,
            'variation_log': var_log[:20]
        }

    def render_custom_text(self, text, paper_style='lined', font_size=36, text_color=None,
                           paper_format='a4',
                           line_gap=1.65,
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
        Renders arbitrary user-typed text applying chosen biological variations,
        with multi-page pagination, paper geometry (A4, Letter, Notebook, Continuous),
        and dynamic line gaps matching notebook ruled lines.
        """
        if not self.active_custom_font:
            raise RuntimeError("No active custom font. Please sample letters, import a font, or compile first.")

        render_res = self.variations_engine.render_varied_text_svg(
            text=text,
            glyph_dict=self.active_custom_font['glyphs'],
            font_size=font_size,
            paper_style=paper_style,
            paper_format=paper_format,
            line_gap=line_gap,
            text_color=text_color,
            letter_spacing=letter_spacing,
            word_spacing=word_spacing,
            prevent_collision=prevent_collision,
            enable_word_grouping=enable_word_grouping,
            word_grouping_tightness=word_grouping_tightness,
            enable_alternates=enable_alternates,
            enable_letter_clustering=enable_letter_clustering,
            clustering_intensity=clustering_intensity,
            enable_baseline_jitter=enable_baseline_jitter,
            enable_angle_jitter=enable_angle_jitter,
            enable_pressure_dynamics=enable_pressure_dynamics
        )

        # Extract combined SVG, log, and individual pages
        rendered_svg = render_res[0]
        var_log = render_res[1]
        pages_svg = getattr(render_res, 'pages_svg', [rendered_svg])
        total_pages = getattr(render_res, 'total_pages', 1)
        page_meta = getattr(render_res, 'page_info', {})

        return {
            'success': True,
            'font_name': self.active_custom_font['name'],
            'text': text,
            'rendered_svg': rendered_svg,
            'pages_svg': pages_svg,
            'num_pages': total_pages,
            'page_meta': page_meta,
            'variation_log': var_log
        }

    def get_printable_alphabet_template(self):
        """Generates a downloadable/printable SVG alphabet sampling sheet with 62 labeled boxes."""
        return self.template_scanner.generate_printable_template_svg()

    def scan_and_extract_alphabet_page(self, img_input):
        """Scans an uploaded image of an alphabet sampling sheet or letter page and extracts all 62 letters."""
        return self.template_scanner.scan_alphabet_page(img_input)

    def create_custom_font_from_image(self, img_input, font_name="MyHandwriting",
                                      paper_style="lined", font_size=36, text_color=None):
        img_np = self._load_image_as_numpy(img_input)
        if img_np is None:
            raise ValueError("Invalid image input: unable to decode.")

        if not self.classifier.is_ready():
            base_dir = os.path.dirname(os.path.abspath(__file__))
            weights_npz = os.path.join(base_dir, 'weights', 'handwriting_cnn.npz')
            if os.path.exists(weights_npz):
                self.classifier.fast_model.load_weights(weights_npz)
            else:
                raise RuntimeError("Model weights not found. Run 'python train.py' first.")

        segmented_chars, binary_img = self.segmenter.segment(img_np)
        if not segmented_chars:
            return {'success': False, 'error': 'No handwriting detected in the provided image.'}

        recognized_chars_data = []
        lines_dict = {}

        for item in segmented_chars:
            char, conf, top3 = self.classifier.predict(item.img_28x28, case_hint=item.case_hint)
            item.predicted_char = char
            item.confidence = conf

            crop_uint8 = (item.img_28x28 * 255).astype(np.uint8)
            _, buf = cv2.imencode('.png', crop_uint8)
            item.crop_b64 = f"data:image/png;base64,{base64.b64encode(buf).decode('utf-8')}"

            char_record = {
                'char': char,
                'confidence': round(conf, 4),
                'top3': [(c, round(p, 4)) for c, p in top3],
                'bbox': list(item.bbox),
                'line_idx': item.line_idx,
                'word_idx': item.word_idx,
                'is_space_after': item.is_space_after,
                'crop_b64': item.crop_b64
            }
            recognized_chars_data.append(char_record)

            if item.line_idx not in lines_dict:
                lines_dict[item.line_idx] = []
            lines_dict[item.line_idx].append((char, item.is_space_after))

        line_strings = []
        for line_idx in sorted(lines_dict.keys()):
            line_str = "".join([ch + (" " if sp else "") for ch, sp in lines_dict[line_idx]]).strip()
            line_strings.append(line_str)
        full_text = "\n".join(line_strings)

        sampled_glyphs, profile = self.glyph_extractor.extract_glyphs_and_profile(segmented_chars)
        completed_glyphs = self.font_synthesizer.complete_font_alphabet(sampled_glyphs, profile)
        varied_glyphs = self.variations_engine.generate_variants_for_glyphs(completed_glyphs, profile)

        svg_font_data = self.svg_font_generator.generate_svg_font_file(
            varied_glyphs, font_name=font_name
        )

        specimen_svg = self.custom_renderer.render_specimen_sheet(
            varied_glyphs, font_name=font_name, profile=profile
        )

        rendered_svg, var_log = self.variations_engine.render_varied_text_svg(
            text=full_text,
            glyph_dict=varied_glyphs,
            font_size=font_size,
            paper_style=paper_style,
            text_color=text_color,
            enable_alternates=True,
            enable_letter_clustering=True,
            clustering_intensity=0.75,
            enable_baseline_jitter=True,
            enable_angle_jitter=True,
            enable_pressure_dynamics=True
        )

        self.active_custom_font = {
            'name': font_name,
            'glyphs': varied_glyphs,
            'profile': profile,
            'svg_font': svg_font_data
        }

        return {
            'success': True,
            'font_name': font_name,
            'recognized_text': full_text,
            'num_characters': len(recognized_chars_data),
            'num_sampled_glyphs': profile['num_sampled'],
            'total_glyphs': len(varied_glyphs) - (1 if ' ' in varied_glyphs else 0),
            'profile': profile,
            'characters': recognized_chars_data,
            'rendered_svg': rendered_svg,
            'specimen_svg': specimen_svg,
            'svg_font_file': svg_font_data
        }

    def _load_image_as_numpy(self, img_input):
        if isinstance(img_input, np.ndarray):
            return img_input
        if isinstance(img_input, Image.Image):
            return np.array(img_input.convert('RGB'))
        if isinstance(img_input, (bytes, io.BytesIO)):
            raw_bytes = img_input.getvalue() if isinstance(img_input, io.BytesIO) else img_input
            nparr = np.frombuffer(raw_bytes, np.uint8)
            return cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
        if isinstance(img_input, str):
            if img_input.startswith('data:image'):
                header, encoded = img_input.split(',', 1)
                img_bytes = base64.b64decode(encoded)
                nparr = np.frombuffer(img_bytes, np.uint8)
                return cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
            elif os.path.exists(img_input):
                return cv2.imread(img_input, cv2.IMREAD_UNCHANGED)
        return None
