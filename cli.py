"""
Command-Line Interface (CLI) for Handwriting AI Recognition & Custom Font Generation.
Usage:
    # Sample input and generate custom font file:
    python cli.py <image_path> --font-name "MyScript" --export-font myfont.svg

    # Type new text with the sampled font:
    python cli.py <image_path> --type "Hello from my custom font!" --output rendered.svg
"""

import os
import sys
import argparse
from pipeline import HandwritingToFontPipeline
from font_engine import PAPER_STYLES


def main():
    parser = argparse.ArgumentParser(
        description="Sample handwritten English input to create a custom digital font."
    )
    parser.add_argument("image", nargs="?", default=None, help="Path to handwritten image file (PNG/JPG/BMP)")
    parser.add_argument(
        "--import-font",
        help="Path to pre-existing TTF/OTF font file or system font key (inkfree, lucida, comic, segoepr, etc.) to import as handwriting"
    )
    parser.add_argument(
        "--font-name",
        default="MyHandwriting",
        help="Name of the generated font (default: MyHandwriting)"
    )
    parser.add_argument(
        "--paper",
        default="lined",
        choices=list(PAPER_STYLES.keys()),
        help=f"Paper background style (default: lined). Options: {', '.join(PAPER_STYLES.keys())}"
    )
    parser.add_argument("--size", type=int, default=38, help="Render font size (default: 38)")
    parser.add_argument(
        "--export-font",
        help="Path to export the generated W3C SVG Font file (.svg)"
    )
    parser.add_argument(
        "--export-specimen",
        help="Path to export the Font Specimen Sheet (.svg)"
    )
    parser.add_argument(
        "--letter-spacing",
        type=float,
        default=0.0,
        help="Letter spacing adjustment in pixels with high magnitude (e.g. -8.0 for tight/lowering, +10.0 for wide, default: 0.0)"
    )
    parser.add_argument(
        "--word-spacing",
        type=float,
        default=1.25,
        help="Inter-word spacing multiplier to prevent words running into each other (default: 1.25, range: 0.5 - 3.0)"
    )
    parser.add_argument(
        "--word-tightness",
        type=float,
        default=0.82,
        help="Word grouping tightness factor (default: 0.82; 0.65=very tight, 1.0=standard font spacing)"
    )
    parser.add_argument(
        "--no-word-grouping",
        action="store_true",
        help="Disable intra-word letter grouping"
    )
    parser.add_argument(
        "--no-letter-clustering",
        action="store_true",
        help="Disable digraph letter pair clustering (e.g. 'ab', 'ac', 'ba')"
    )
    parser.add_argument(
        "--type",
        dest="typed_text",
        help="Render custom newly typed sentence using the sampled font"
    )
    parser.add_argument("--output", "-o", help="Path to save output rendered image or SVG")

    args = parser.parse_args()

    pipe = HandwritingToFontPipeline()

    if args.import_font:
        print(f"[+] Importing pre-existing font '{args.import_font}' as handwriting...")
        result = pipe.import_preexisting_font(
            font_source=args.import_font,
            font_name=args.font_name,
            paper_style=args.paper,
            font_size=args.size
        )
    elif args.image:
        if not os.path.exists(args.image):
            print(f"Error: File not found: {args.image}", file=sys.stderr)
            sys.exit(1)

        print(f"[+] Sampling glyphs from '{args.image}' to build font '{args.font_name}'...")
        result = pipe.create_custom_font_from_image(
            args.image,
            font_name=args.font_name,
            paper_style=args.paper,
            font_size=args.size
        )
    else:
        print("Error: Please provide either an image path or --import-font <path_or_key>", file=sys.stderr)
        sys.exit(1)

    if not result.get('success'):
        print(f"[-] Error: {result.get('error')}", file=sys.stderr)
        sys.exit(1)

    print("\n" + "=" * 65)
    print(f"  CUSTOM HANDWRITING FONT CREATED: {result['font_name']}  ")
    print("=" * 65)
    print(f"Input Recognized Text: {result.get('recognized_text', 'Imported from pre-existing font')}")
    print(f"Directly Sampled Glyphs: {result['num_sampled_glyphs']} characters")
    print(f"Style-Synthesized Glyphs: {result['total_glyphs'] - result['num_sampled_glyphs']} characters")
    print(f"Total Available Glyphs: {result['total_glyphs']} (A-Z, a-z, 0-9)")
    prof = result['profile']
    print(f"Learned Style Profile: Slant {prof['median_slant_deg']:.1f}deg, Stroke Width {prof['median_stroke_width']:.1f}px, Aspect Ratio {prof['avg_aspect_ratio']:.2f}")
    print("=" * 65)

    # 1. Export SVG Font file if requested or by default
    font_file_path = args.export_font or f"{args.font_name}.svg"
    with open(font_file_path, 'w', encoding='utf-8') as f:
        f.write(result['svg_font_file'])
    print(f"[+] Exported W3C SVG Font file to: {font_file_path}")

    # 2. Export Specimen Sheet if requested
    if args.export_specimen:
        with open(args.export_specimen, 'w', encoding='utf-8') as f:
            f.write(result['specimen_svg'])
        print(f"[+] Exported Font Specimen Sheet to: {args.export_specimen}")

    # 3. Render custom typed text or input text with variations
    text_to_render = args.typed_text or result['recognized_text']
    rendered_res = pipe.render_custom_text(
        text=text_to_render,
        paper_style=args.paper,
        font_size=args.size,
        letter_spacing=args.letter_spacing,
        word_spacing=args.word_spacing,
        enable_word_grouping=not args.no_word_grouping,
        word_grouping_tightness=args.word_tightness,
        enable_letter_clustering=not args.no_letter_clustering,
        clustering_intensity=0.85,
        enable_alternates=True,
        enable_baseline_jitter=True,
        enable_angle_jitter=True,
        enable_pressure_dynamics=True
    )

    out_file = args.output or f"{args.font_name}_preview.svg"
    with open(out_file, 'w', encoding='utf-8') as f:
        f.write(rendered_res['rendered_svg'])
    print(f"[+] Saved text preview rendered with biological variations to: {out_file}")


if __name__ == '__main__':
    main()
