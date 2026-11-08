"""
Flask Web Application for Handwriting AI Recognition & Custom Font Generation Studio.
Allows users to sample letters individually OR import pre-existing fonts as handwriting,
generates biological variations (including notebook-style tight letter clustering),
and renders live documents.
"""

import os
import io
import json
import base64
from flask import Flask, render_template, request, jsonify, send_file, Response
from flask_cors import CORS

from pipeline import HandwritingToFontPipeline
from font_engine import PAPER_STYLES
from model import CLASSES, UPPERCASE, LOWERCASE, DIGITS
from dataset_generator import render_base_character

app = Flask(__name__)
CORS(app)

pipeline = HandwritingToFontPipeline()


@app.route('/')
def index():
    return render_template(
        'index.html',
        paper_styles=PAPER_STYLES,
        uppercase=UPPERCASE,
        lowercase=LOWERCASE,
        digits=DIGITS
    )


@app.route('/api/system-fonts', methods=['GET'])
def get_system_fonts():
    """
    Returns available system handwriting and script fonts.
    """
    fonts = pipeline.font_importer.get_available_system_fonts()
    return jsonify({'fonts': fonts})


@app.route('/api/import-font', methods=['POST'])
def import_font():
    """
    Imports a pre-existing TrueType (.ttf) or OpenType (.otf) font (from system or upload),
    samples all 62 alphanumeric glyphs as handwriting, and compiles it.
    """
    try:
        data = request.get_json(force=True)
        font_key = data.get('font_key')
        font_file_b64 = data.get('font_file')
        font_name = data.get('font_name', 'ImportedHandwriting').strip() or 'ImportedHandwriting'
        paper_style = data.get('paper', 'lined')
        font_size = int(data.get('size', 38))
        text_color = data.get('color', None)

        font_source = font_file_b64 if font_file_b64 else font_key
        if not font_source:
            return jsonify({'success': False, 'error': 'No font source or key provided'}), 400

        result = pipeline.import_preexisting_font(
            font_source=font_source,
            font_name=font_name,
            paper_style=paper_style,
            font_size=font_size,
            text_color=text_color
        )
        return jsonify(result)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/compile-letter-samples', methods=['POST'])
def compile_letter_samples():
    """
    Receives user-sampled letters dict: { 'A': data_url, 'B': data_url, ... }
    and compiles them into a custom font with variations.
    """
    try:
        data = request.get_json(force=True)
        letter_samples = data.get('letters', {})
        font_name = data.get('font_name', 'MyHandwriting').strip() or 'MyHandwriting'
        paper_style = data.get('paper', 'lined')
        font_size = int(data.get('size', 38))
        text_color = data.get('color', None)

        if not letter_samples:
            return jsonify({'success': False, 'error': 'No letter samples provided'}), 400

        result = pipeline.compile_font_from_letter_samples(
            letter_samples_dict=letter_samples,
            font_name=font_name,
            paper_style=paper_style,
            font_size=font_size,
            text_color=text_color
        )
        return jsonify(result)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/render-custom-font', methods=['POST'])
def render_with_custom_font():
    """
    Renders user-typed text in real-time using their active sampled handwriting font
    with chosen biological stylistic variations, including notebook-style letter clustering.
    """
    try:
        data = request.get_json(force=True)
        text = data.get('text', '')
        paper_style = data.get('paper', 'lined')
        paper_format = data.get('paper_format', 'a4')
        line_gap = float(data.get('line_gap', 1.65))
        font_size = int(data.get('size', 38))
        text_color = data.get('color', None)

        letter_spacing = float(data.get('letter_spacing', 0.0))
        word_spacing = float(data.get('word_spacing', 1.25))
        prevent_collision = bool(data.get('prevent_collision', True))

        enable_word_grouping = data.get('enable_word_grouping', True)
        word_grouping_tightness = float(data.get('word_grouping_tightness', 0.82))
        enable_alternates = data.get('enable_alternates', True)
        enable_letter_clustering = data.get('enable_letter_clustering', True)
        clustering_intensity = float(data.get('clustering_intensity', 0.75))
        enable_baseline_jitter = data.get('enable_baseline_jitter', True)
        enable_angle_jitter = data.get('enable_angle_jitter', True)
        enable_pressure_dynamics = data.get('enable_pressure_dynamics', True)

        result = pipeline.render_custom_text(
            text=text,
            paper_style=paper_style,
            paper_format=paper_format,
            line_gap=line_gap,
            font_size=font_size,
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
        return jsonify(result)

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/alphabet-template-sheet', methods=['GET'])
def download_alphabet_template_sheet():
    """Generates and downloads a printable W3C SVG Alphabet Sampling Sheet with 62 labeled boxes."""
    try:
        svg_content = pipeline.get_printable_alphabet_template()
        response = Response(svg_content, mimetype='image/svg+xml')
        response.headers['Content-Disposition'] = 'attachment; filename="ScriptMorph_Alphabet_Sampling_Sheet.svg"'
        return response
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/scan-alphabet-page', methods=['POST'])
def scan_alphabet_page():
    """
    Accepts a scan/photo of an alphabet sheet (or handwritten page with letters written out),
    detects each letter, crops the glyph, classifies with CNN/NumPy OCR, and returns the letter set.
    """
    try:
        img_input = None
        if 'page_image' in request.files:
            file = request.files['page_image']
            img_bytes = file.read()
            nparr = np.frombuffer(img_bytes, np.uint8)
            img_input = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
        elif request.is_json:
            data = request.get_json(force=True)
            img_input = data.get('page_image')

        if img_input is None:
            return jsonify({'success': False, 'error': 'No image provided. Upload a file or send base64.'}), 400

        result = pipeline.scan_and_extract_alphabet_page(img_input)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/quick-sample-palette', methods=['GET'])
def get_quick_sample_palette():
    import cv2
    base_font = r"C:\Windows\Fonts\Inkfree.ttf"
    if not os.path.exists(base_font):
        base_font = r"C:\Windows\Fonts\comic.ttf"

    palette = {}
    for char in CLASSES:
        base = render_base_character(char, base_font, font_size=40)
        inv = 255 - base
        _, buf = cv2.imencode('.png', inv)
        b64 = base64.b64encode(buf).decode('utf-8')
        palette[char] = f"data:image/png;base64,{b64}"

    return jsonify({'palette': palette})


@app.route('/api/download-font-file', methods=['POST'])
def download_font_file():
    try:
        data = request.get_json(force=True)
        svg_font = data.get('svg_font_file', '')
        font_name = data.get('font_name', 'MyHandwriting').replace(' ', '_')

        if not svg_font and pipeline.active_custom_font:
            svg_font = pipeline.active_custom_font['svg_font']

        return Response(
            svg_font,
            mimetype="image/svg+xml",
            headers={"Content-Disposition": f"attachment;filename={font_name}.svg"}
        )
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"[*] Starting Custom Handwriting Font Studio on http://localhost:{port}")
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)
