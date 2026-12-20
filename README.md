# ScriptMorph 

> **AI-Powered Handwriting-to-Font Engine & Student Notebook Document Studio**
>
> Sample your own handwritten English, scan whole alphabet pages, import existing fonts, generate multi-variant glyphs, and type realistic handwritten documents with authentic notebook letter clustering, paper formatting, and automatic page breaking.
>
> Hosted on render: https://scriptmorph-ai-fiuo.onrender.com
---

## ✨ Features

- ✍️ **Guided Character Sampling Station**: Interactive drawing canvas with typographic guidelines (Cap height, x-height, baseline, descender) for all 62 alphanumeric characters (`A-Z`, `a-z`, `0-9`).
- 📸 **Batch Alphabet Page Scanner**: Download our 62-box printable template sheet or upload any photo/scan of written letters. The AI segments, classifies, and loads all 62 characters into your font in one click!
- 📥 **Pre-existing Font Importer**: Import `.ttf` or `.otf` fonts (or Windows system handwriting fonts like *Ink Free*, *Segoe Print*, *Lucida Handwriting*) and convert them directly into custom handwriting fonts.
- 🧬 **Biological Handwriting Variations Engine**:
  - **Contextual Alternates**: 3 unique variants per character (Variant A, B, C) that alternate to prevent repetitive "clone" looks.
  - **High-Magnitude Letter Spacing**: Adjust tracking from `-16px` (tight cursive) to `+28px` (relaxed print).
  - **Word Tightening & Digraph Clustering**: Eliminates isolated letters (like `'a'` floating away from words) by clustering common pairs (`ab`, `ac`, `th`, `ll`) into natural handwriting units.
  - **Stroke Collision Guard**: Prevents letters from crashing into inner bowls while maintaining cursive joints.
  - **Natural Baseline Drift & Angle Jitter**: Simulates human hand tremor and writing micro-rotations.
- 📄 **Multi-Page Pagination & Page Breaking**:
  - Paper formats: **A4 Notebook**, **US Letter**, **Ruled Notebook**, and **Continuous Roll**.
  - Dynamic line gap slider (`1.2x` to `2.4x`) aligning handwriting to notebook ruled lines.
  - Automatic page breaks when text exceeds printable height, with page numbers, Date/Page headers, and red left margins.
- 💾 **Export Options**: Download compiled **W3C SVG Font files (`.svg`)**, multi-page document SVGs, or high-res specimen posters.

---

## 🚀 Quickstart (Local)

### 1. Clone the repository
```bash
git clone https://github.com/your-username/ScriptMorph-AI.git
cd ScriptMorph-AI
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the application
```bash
python app.py
```
Open **`http://localhost:5000`** in your browser!

---

## ☁️ 1-Click Cloud Hosting

This repository is **pre-configured for production hosting** with Gunicorn, Docker, and Render configuration files.

### Deploy to Render (Free)
1. Push this repository to GitHub.
2. Sign in to [Render.com](https://render.com/).
3. Click **New +** $\rightarrow$ **Web Service** $\rightarrow$ select your GitHub repository.
4. Render will automatically detect `render.yaml` or you can set:
   - **Environment**: `Python`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn app:app --workers 2 --threads 4 --timeout 120 --bind 0.0.0.0:$PORT`
5. Click **Create Web Service**! You get an instant `https://your-app.onrender.com` link.

### Deploy to Railway
1. Sign in to [Railway.app](https://railway.app/).
2. Click **New Project** $\rightarrow$ **Deploy from GitHub repo**.
3. Railway automatically detects `Procfile` / `Dockerfile` and deploys your web studio.

### Deploy with Docker
```bash
# Build Docker image
docker build -t scriptmorph-ai .

# Run container
docker run -p 5000:5000 scriptmorph-ai
```

---

## 💻 CLI Usage

You can also use ScriptMorph AI directly from the command line:

```bash
# Import a font and render with tight letter spacing and A4 page breaking:
python cli.py --import-font inkfree --type "abcd abcd" --letter-spacing -2.0 --word-spacing 1.35 --output preview.svg

# Sample a handwritten image:
python cli.py my_handwriting.png --font-name "MyScript" --export-font myfont.svg
```

---

## 📁 Repository Structure

```text
ScriptMorph-AI/
├── app.py                   # Flask Web API & application controller
├── cli.py                   # Command-line interface
├── pipeline.py              # Main orchestrator pipeline
├── template_scanner.py      # Batch alphabet sheet scanner & template generator
├── glyph_variations.py      # Biological variations & multi-page pagination engine
├── glyph_extractor.py       # Vector contour extractor & profile learner
├── font_importer.py         # TTF / OTF font importer
├── font_synthesizer.py      # Style-transfer completion for unsampled letters
├── custom_font_renderer.py  # Document & specimen poster renderer
├── svg_font_generator.py    # W3C SVG Font compiler
├── segmenter.py             # Computer vision character segmenter
├── model.py                 # 62-class CNN model & FastNumPyClassifier
├── static/                  # CSS styling, icons, and frontend JavaScript
├── templates/               # HTML5 Studio interface
├── weights/                 # Pre-trained CNN weights (numpy & keras)
├── fonts/                   # Bundled fallback typography fonts
├── Dockerfile               # Universal container deployment specification
├── render.yaml              # Render.com 1-click cloud deploy config
├── Procfile                 # Gunicorn WSGI cloud specification
├── requirements.txt         # Production dependencies
└── README.md                # Documentation
```

---

## 📜 License

Released under the [MIT License](LICENSE).
