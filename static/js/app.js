/**
 * ScriptMorph AI - Guided Handwriting Font & Variations Studio Controller
 * Manages character sampling, font importing (.ttf/.otf), multi-variant generation,
 * notebook-style letter clustering/proximity dynamics, and live typing sandbox.
 */

document.addEventListener('DOMContentLoaded', () => {
  const UPPERCASE = Array.from({ length: 26 }, (_, i) => String.fromCharCode(65 + i));
  const LOWERCASE = Array.from({ length: 26 }, (_, i) => String.fromCharCode(97 + i));
  const DIGITS = Array.from({ length: 10 }, (_, i) => String(i));
  const ALL_CHARS = [...UPPERCASE, ...LOWERCASE, ...DIGITS];

  // State
  let activeCharIndex = 0;
  let activeCategoryFilter = 'all';
  let sampledLetters = {};
  let currentFontData = null;
  let typingDebounceTimer = null;
  let uploadedFontFileB64 = null;

  // DOM Elements
  const canvas = document.getElementById('char-canvas');
  const ctx = canvas.getContext('2d');
  const activeCharDisplay = document.getElementById('active-char-display');
  const activeCategoryDisplay = document.getElementById('active-category-display');
  const samplingProgressBadge = document.getElementById('sampling-progress-badge');

  const btnPrevLetter = document.getElementById('btn-prev-letter');
  const btnNextLetter = document.getElementById('btn-next-letter');
  const btnClearChar = document.getElementById('btn-clear-char');
  const btnSaveChar = document.getElementById('btn-save-char');
  const penSizeSlider = document.getElementById('pen-size');
  const penSizeVal = document.getElementById('pen-size-val');

  const letterChipsContainer = document.getElementById('letter-chips-container');
  const trayTabBtns = document.querySelectorAll('.tray-tab-btn');
  const btnQuickFill = document.getElementById('btn-quick-fill');
  const btnResetAll = document.getElementById('btn-reset-all');
  const fontNameInput = document.getElementById('font-name-input');
  const btnCompileFont = document.getElementById('btn-compile-font');

  // Alphabet Page Scanner Elements
  const btnOpenScanSheet = document.getElementById('btn-open-scan-sheet');
  const modalScanSheet = document.getElementById('modal-scan-sheet');
  const btnCloseScanModal = document.getElementById('btn-close-scan-modal');
  const btnCancelScan = document.getElementById('btn-cancel-scan');
  const sheetDropzone = document.getElementById('sheet-dropzone');
  const sheetFileInput = document.getElementById('sheet-file-input');
  const sheetDropLabel = document.getElementById('sheet-drop-label');
  const scanStatusBox = document.getElementById('scan-status-box');
  const scanStatusText = document.getElementById('scan-status-text');
  const scannedPreviewContainer = document.getElementById('scanned-preview-container');
  const scannedDetectedCount = document.getElementById('scanned-detected-count');
  const scannedChipsGrid = document.getElementById('scanned-chips-grid');
  const btnApplyScannedLetters = document.getElementById('btn-apply-scanned-letters');

  // Font Importer Modal Elements
  const btnOpenFontImport = document.getElementById('btn-open-font-import');
  const modalImportFont = document.getElementById('modal-import-font');
  const btnCloseModal = document.getElementById('btn-close-modal');
  const btnCancelImport = document.getElementById('btn-cancel-import');
  const btnConfirmImport = document.getElementById('btn-confirm-import');
  const selectSystemFont = document.getElementById('select-system-font');
  const fontFileDropzone = document.getElementById('font-file-dropzone');
  const fontFileInput = document.getElementById('font-file-input');
  const fontDropLabel = document.getElementById('font-drop-label');
  const importFontNameInput = document.getElementById('import-font-name-input');

  // Studio Output Views & Pagination
  const viewTypeBtn = document.getElementById('view-type-btn');
  const viewSpecimenBtn = document.getElementById('view-specimen-btn');
  const viewVariantsBtn = document.getElementById('view-variants-btn');
  const paperSelect = document.getElementById('paper-select');
  const paperFormatSelect = document.getElementById('paper-format-select');
  const fontSizeSlider = document.getElementById('font-size-slider');
  const fontSizeVal = document.getElementById('font-size-val');
  const lineGapSlider = document.getElementById('line-gap-slider');
  const lineGapVal = document.getElementById('line-gap-val');

  const pagePaginationBar = document.getElementById('page-pagination-bar');
  const pageCounterBadge = document.getElementById('page-counter-badge');
  const pageLinesBadge = document.getElementById('page-lines-badge');
  const btnPrevPage = document.getElementById('btn-prev-page');
  const btnNextPage = document.getElementById('btn-next-page');
  const pageJumpSelect = document.getElementById('page-jump-select');

  let currentPagesSvg = [];
  let currentStackedSvg = '';
  let activePageNum = 0; // 0 = all stacked, 1..N = single page
  let scannedLettersTemp = {};

  const emptyState = document.getElementById('empty-state');
  const renderedView = document.getElementById('rendered-view');
  const specimenView = document.getElementById('specimen-view');
  const variantsGalleryView = document.getElementById('variants-gallery-view');
  const svgStage = document.getElementById('svg-stage');
  const specimenStage = document.getElementById('specimen-stage');
  const variantsShowcaseGrid = document.getElementById('variants-showcase-grid');

  const typingSection = document.getElementById('typing-section');
  const typeSandboxInput = document.getElementById('type-sandbox-input');
  const activeFontBadge = document.getElementById('active-font-badge');

  // Variations Hub Elements
  const variationsHub = document.getElementById('variations-hub');
  const varToggleLetterSpacing = document.getElementById('var-toggle-letter-spacing');
  const letterSpacingSlider = document.getElementById('letter-spacing-slider');
  const letterSpacingVal = document.getElementById('letter-spacing-val');

  const varToggleWordSpacing = document.getElementById('var-toggle-word-spacing');
  const wordSpacingSlider = document.getElementById('word-spacing-slider');
  const wordSpacingVal = document.getElementById('word-spacing-val');

  const varToggleCollision = document.getElementById('var-toggle-collision');

  const varToggleWordGrouping = document.getElementById('var-toggle-word-grouping');
  const wordGroupingSlider = document.getElementById('word-grouping-slider');
  const wordGroupingVal = document.getElementById('word-grouping-val');

  const varToggleClustering = document.getElementById('var-toggle-clustering');
  const clusteringSlider = document.getElementById('clustering-slider');
  const clusteringVal = document.getElementById('clustering-val');

  const varToggleAlternates = document.getElementById('var-toggle-alternates');
  const varToggleBaseline = document.getElementById('var-toggle-baseline');
  const varToggleAngle = document.getElementById('var-toggle-angle');
  const varTogglePressure = document.getElementById('var-toggle-pressure');
  const btnApplyVariations = document.getElementById('btn-apply-variations');
  const variationStatusText = document.getElementById('variation-status-text');

  const presetNotebook = document.getElementById('preset-notebook');
  const presetCasual = document.getElementById('preset-casual');
  const presetUniform = document.getElementById('preset-uniform');

  const exportBar = document.getElementById('export-bar');
  const btnDownloadFont = document.getElementById('btn-download-font');
  const btnDownloadSvg = document.getElementById('btn-download-svg');
  const btnDownloadSpecimen = document.getElementById('btn-download-specimen');

  // --- Drawing Logic ---
  let isDrawing = false;
  let points = [];
  let penSize = 7;

  function initCanvas() {
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }
  initCanvas();

  function getPointerPos(e) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    let clientX = e.clientX;
    let clientY = e.clientY;
    if (e.touches && e.touches.length > 0) {
      clientX = e.touches[0].clientX;
      clientY = e.touches[0].clientY;
    }
    return {
      x: (clientX - rect.left) * scaleX,
      y: (clientY - rect.top) * scaleY
    };
  }

  function startDrawing(e) {
    e.preventDefault();
    isDrawing = true;
    points = [getPointerPos(e)];
  }

  function draw(e) {
    if (!isDrawing) return;
    e.preventDefault();
    const pt = getPointerPos(e);
    points.push(pt);

    ctx.lineWidth = penSize;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.strokeStyle = '#000000';

    if (points.length > 2) {
      const p1 = points[points.length - 3];
      const p2 = points[points.length - 2];
      const p3 = points[points.length - 1];
      const mid1 = { x: (p1.x + p2.x) / 2, y: (p1.y + p2.y) / 2 };
      const mid2 = { x: (p2.x + p3.x) / 2, y: (p2.y + p3.y) / 2 };

      ctx.beginPath();
      ctx.moveTo(mid1.x, mid1.y);
      ctx.quadraticCurveTo(p2.x, p2.y, mid2.x, mid2.y);
      ctx.stroke();
    } else if (points.length === 2) {
      ctx.beginPath();
      ctx.moveTo(points[0].x, points[0].y);
      ctx.lineTo(points[1].x, points[1].y);
      ctx.stroke();
    }
  }

  function stopDrawing() {
    if (!isDrawing) return;
    isDrawing = false;
    points = [];
  }

  canvas.addEventListener('mousedown', startDrawing);
  canvas.addEventListener('mousemove', draw);
  window.addEventListener('mouseup', stopDrawing);

  canvas.addEventListener('touchstart', startDrawing, { passive: false });
  canvas.addEventListener('touchmove', draw, { passive: false });
  canvas.addEventListener('touchend', stopDrawing);

  penSizeSlider.addEventListener('input', (e) => {
    penSize = parseInt(e.target.value, 10);
    penSizeVal.textContent = `${penSize}px`;
  });

  function isCanvasEmpty() {
    const data = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
    for (let i = 0; i < data.length; i += 4) {
      if (data[i] < 220 || data[i+1] < 220 || data[i+2] < 220) {
        return false;
      }
    }
    return true;
  }

  // --- Character Grid & Navigation ---
  function buildLetterChips() {
    letterChipsContainer.innerHTML = '';
    ALL_CHARS.forEach((char, idx) => {
      let isVisible = true;
      if (activeCategoryFilter === 'upper' && !UPPERCASE.includes(char)) isVisible = false;
      if (activeCategoryFilter === 'lower' && !LOWERCASE.includes(char)) isVisible = false;
      if (activeCategoryFilter === 'digits' && !DIGITS.includes(char)) isVisible = false;

      if (!isVisible) return;

      const chip = document.createElement('div');
      chip.className = `letter-chip ${idx === activeCharIndex ? 'active' : ''} ${sampledLetters[char] ? 'sampled' : ''}`;
      chip.textContent = char;
      chip.addEventListener('click', () => {
        saveCurrentChar();
        selectCharacterByIndex(idx);
      });
      letterChipsContainer.appendChild(chip);
    });
  }

  function selectCharacterByIndex(idx) {
    activeCharIndex = (idx + ALL_CHARS.length) % ALL_CHARS.length;
    const char = ALL_CHARS[activeCharIndex];

    activeCharDisplay.textContent = char;
    if (UPPERCASE.includes(char)) {
      activeCategoryDisplay.textContent = '(Uppercase)';
    } else if (LOWERCASE.includes(char)) {
      activeCategoryDisplay.textContent = '(Lowercase)';
    } else {
      activeCategoryDisplay.textContent = '(Numeral)';
    }

    initCanvas();
    if (sampledLetters[char]) {
      const img = new Image();
      img.onload = () => ctx.drawImage(img, 0, 0);
      img.src = sampledLetters[char];
    }

    buildLetterChips();
    updateProgressBadge();
  }

  function saveCurrentChar() {
    const char = ALL_CHARS[activeCharIndex];
    if (!isCanvasEmpty()) {
      sampledLetters[char] = canvas.toDataURL('image/png');
    }
    updateProgressBadge();
    buildLetterChips();
  }

  function updateProgressBadge() {
    const count = Object.keys(sampledLetters).length;
    samplingProgressBadge.textContent = `${count} / 62 Letters Sampled`;
    if (count > 0) {
      btnCompileFont.innerHTML = `<span class="btn-icon">⚡</span> Compile & Create Font from ${count} Sampled Letters`;
    } else {
      btnCompileFont.innerHTML = `<span class="btn-icon">⚡</span> Compile & Create Font from Sampled Letters`;
    }
  }

  btnClearChar.addEventListener('click', () => {
    initCanvas();
    const char = ALL_CHARS[activeCharIndex];
    delete sampledLetters[char];
    updateProgressBadge();
    buildLetterChips();
  });

  btnSaveChar.addEventListener('click', () => {
    saveCurrentChar();
    selectCharacterByIndex(activeCharIndex + 1);
  });

  btnNextLetter.addEventListener('click', () => {
    saveCurrentChar();
    selectCharacterByIndex(activeCharIndex + 1);
  });

  btnPrevLetter.addEventListener('click', () => {
    saveCurrentChar();
    selectCharacterByIndex(activeCharIndex - 1);
  });

  trayTabBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      trayTabBtns.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      activeCategoryFilter = btn.getAttribute('data-filter');
      buildLetterChips();
    });
  });

  btnQuickFill.addEventListener('click', async () => {
    btnQuickFill.disabled = true;
    btnQuickFill.innerHTML = '<span>⏳</span> Loading...';
    try {
      const res = await fetch('/api/quick-sample-palette');
      const data = await res.json();
      if (data.palette) {
        sampledLetters = { ...sampledLetters, ...data.palette };
        showToast('All 62 letters populated with sample strokes! Ready to compile.');
        selectCharacterByIndex(activeCharIndex);
      }
    } catch (err) {
      showToast('Error loading quick sample palette.');
    } finally {
      btnQuickFill.disabled = false;
      btnQuickFill.innerHTML = '<span>⚡</span> Quick-Fill';
    }
  });

  btnResetAll.addEventListener('click', () => {
    sampledLetters = {};
    initCanvas();
    updateProgressBadge();
    buildLetterChips();
    showToast('Reset all sampled letters.');
  });

  // --- Font Importer Modal ---
  btnOpenFontImport.addEventListener('click', () => {
    modalImportFont.style.display = 'flex';
  });

  btnCloseModal.addEventListener('click', () => {
    modalImportFont.style.display = 'none';
  });

  btnCancelImport.addEventListener('click', () => {
    modalImportFont.style.display = 'none';
  });

  fontFileDropzone.addEventListener('click', () => fontFileInput.click());

  fontFileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
      const reader = new FileReader();
      reader.onload = (evt) => {
        uploadedFontFileB64 = evt.target.result;
        fontDropLabel.textContent = `Selected: ${file.name}`;
        fontFileDropzone.classList.add('dragover');
        importFontNameInput.value = file.name.replace(/\.[^/.]+$/, "");
      };
      reader.readAsDataURL(file);
    }
  });

  btnConfirmImport.addEventListener('click', async () => {
    const fontName = importFontNameInput.value.trim() || 'ImportedFont';
    btnConfirmImport.disabled = true;
    btnConfirmImport.innerHTML = '<span>⏳</span> Importing & Extracting Glyphs...';

    try {
      const payload = {
        font_name: fontName,
        paper: paperSelect.value,
        size: parseInt(fontSizeSlider.value, 10)
      };

      if (uploadedFontFileB64) {
        payload.font_file = uploadedFontFileB64;
      } else {
        payload.font_key = selectSystemFont.value;
      }

      const res = await fetch('/api/import-font', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });

      const result = await res.json();
      if (!result.success) {
        showToast(`Import Error: ${result.error || 'Failed'}`);
        return;
      }

      // Populate letter tray with all 62 imported letters
      if (result.letter_b64) {
        sampledLetters = { ...result.letter_b64 };
      }

      currentFontData = result;
      fontNameInput.value = result.font_name;
      displayCompiledFont(result);

      modalImportFont.style.display = 'none';
      selectCharacterByIndex(0);
      showToast(`Font "${result.font_name}" imported as handwriting! Ready to type.`);

    } catch (err) {
      showToast(`Import failed: ${err.message}`);
    } finally {
      btnConfirmImport.disabled = false;
      btnConfirmImport.innerHTML = '<span>📥</span> Import & Convert to Handwriting Glyphs';
    }
  });

  // --- Alphabet Page Scanner Modal & Actions ---
  btnOpenScanSheet.addEventListener('click', () => {
    modalScanSheet.style.display = 'flex';
  });

  btnCloseScanModal.addEventListener('click', () => {
    modalScanSheet.style.display = 'none';
  });

  btnCancelScan.addEventListener('click', () => {
    modalScanSheet.style.display = 'none';
  });

  sheetDropzone.addEventListener('click', () => sheetFileInput.click());
  sheetFileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files[0]) {
      handleSheetUpload(e.target.files[0]);
    }
  });

  sheetDropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    sheetDropzone.classList.add('dragover');
  });
  sheetDropzone.addEventListener('dragleave', () => sheetDropzone.classList.remove('dragover'));
  sheetDropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    sheetDropzone.classList.remove('dragover');
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleSheetUpload(e.dataTransfer.files[0]);
    }
  });

  async function handleSheetUpload(file) {
    sheetDropLabel.textContent = `Selected: ${file.name} (${Math.round(file.size / 1024)} KB)`;
    scanStatusBox.style.display = 'flex';
    scanStatusText.textContent = `Scanning "${file.name}" with OCR & segmenting letter boxes...`;
    scannedPreviewContainer.style.display = 'none';
    btnApplyScannedLetters.disabled = true;

    const formData = new FormData();
    formData.append('page_image', file);

    try {
      const res = await fetch('/api/scan-alphabet-page', {
        method: 'POST',
        body: formData
      });
      const data = await res.json();
      if (!data.success) {
        scanStatusText.textContent = `Scan error: ${data.error || 'Failed to detect letters.'}`;
        return;
      }

      scanStatusBox.style.display = 'none';
      scannedLettersTemp = data.letters || {};
      scannedDetectedCount.textContent = `Detected: ${data.num_detected} / 62 characters`;
      scannedChipsGrid.innerHTML = '';

      if (data.detected_details) {
        data.detected_details.forEach(item => {
          const chip = document.createElement('div');
          chip.className = `scanned-chip ${item.detected ? 'detected' : ''}`;
          if (item.crop_b64) {
            chip.innerHTML = `<img src="${item.crop_b64}" alt="${item.char}"><span>${item.char}</span>`;
          } else {
            chip.innerHTML = `<span style="color:#64748b; font-size:1.1rem; padding:4px;">-</span><span>${item.char}</span>`;
          }
          scannedChipsGrid.appendChild(chip);
        });
      }

      scannedPreviewContainer.style.display = 'block';
      btnApplyScannedLetters.disabled = false;
      showToast(`Sheet scanned! Detected ${data.num_detected} / 62 letters.`);
    } catch (err) {
      scanStatusText.textContent = `Error: ${err.message}`;
    }
  }

  btnApplyScannedLetters.addEventListener('click', () => {
    const keys = Object.keys(scannedLettersTemp);
    if (keys.length === 0) return;
    sampledLetters = { ...sampledLetters, ...scannedLettersTemp };
    modalScanSheet.style.display = 'none';
    updateProgressBadge();
    selectCharacterByIndex(0);
    showToast(`Applied ${keys.length} scanned letters to sampling station! ✨ Click Compile Font.`);
  });

  // --- Compile Font ---
  btnCompileFont.addEventListener('click', async () => {
    saveCurrentChar();
    const count = Object.keys(sampledLetters).length;
    if (count === 0) {
      showToast('Please sample at least a few letters first (or click Quick-Fill / Import Font)!');
      return;
    }

    const fontName = fontNameInput.value.trim() || 'MyHandwriting';

    btnCompileFont.disabled = true;
    btnCompileFont.innerHTML = '<span class="btn-icon">⏳</span> Vectorizing Glyphs & Generating Variations...';

    try {
      const payload = {
        letters: sampledLetters,
        font_name: fontName,
        paper: paperSelect.value,
        size: parseInt(fontSizeSlider.value, 10)
      };

      const response = await fetch('/api/compile-letter-samples', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });

      const result = await response.json();

      if (!result.success) {
        showToast(`Error: ${result.error || 'Failed to compile font'}`);
        return;
      }

      currentFontData = result;
      displayCompiledFont(result);
      showToast(`Font "${result.font_name}" created with notebook clustering & 3 variations per letter!`);

    } catch (err) {
      showToast(`Error: ${err.message}`);
    } finally {
      btnCompileFont.disabled = false;
      updateProgressBadge();
    }
  });

  function displayCompiledFont(data) {
    emptyState.style.display = 'none';
    renderedView.style.display = 'block';
    specimenView.style.display = 'none';
    variantsGalleryView.style.display = 'none';

    viewTypeBtn.classList.add('active');
    viewSpecimenBtn.classList.remove('active');
    viewVariantsBtn.classList.remove('active');

    currentStackedSvg = data.rendered_svg;
    currentPagesSvg = data.pages_svg || [data.rendered_svg];
    activePageNum = 0;
    svgStage.innerHTML = currentStackedSvg;
    specimenStage.innerHTML = data.specimen_svg;

    updatePaginationUI(data.num_pages || 1, data.page_meta || {});

    // Populate Variants Showcase Gallery
    if (data.variants_showcase && data.variants_showcase.length > 0) {
      variantsShowcaseGrid.innerHTML = '';
      data.variants_showcase.forEach(v => {
        const card = document.createElement('div');
        card.className = 'variant-card';
        card.innerHTML = `
          <div class="variant-card-char">${v.char}</div>
          <div class="variant-glyph-strip">
            <div class="variant-subbox">
              <svg viewBox="0 0 1000 1000"><path d="${v.variant_a}" fill="#f0f3fa" /></svg>
              <span>Var A</span>
            </div>
            <div class="variant-subbox">
              <svg viewBox="0 0 1000 1000"><path d="${v.variant_b}" fill="#c4b5fd" /></svg>
              <span>Var B</span>
            </div>
            <div class="variant-subbox">
              <svg viewBox="0 0 1000 1000"><path d="${v.variant_c}" fill="#ec4899" /></svg>
              <span>Var C</span>
            </div>
          </div>
        `;
        variantsShowcaseGrid.appendChild(card);
      });
    }

    typingSection.style.display = 'flex';
    typeSandboxInput.value = "Madam rides the Bus by Vallikannan with meticulous planning.";
    activeFontBadge.textContent = `${data.font_name}.svg`;

    variationsHub.style.display = 'flex';
    exportBar.style.display = 'flex';
    updateVariationStatusText();
  }

  function updatePaginationUI(numPages, pageMeta) {
    if (!pagePaginationBar) return;
    if (numPages > 1 || (pageMeta && pageMeta.format_id !== 'continuous')) {
      pagePaginationBar.style.display = 'flex';
      const fmtName = pageMeta && pageMeta.format_name ? pageMeta.format_name : 'A4';
      pageCounterBadge.textContent = `📄 ${numPages} Page${numPages > 1 ? 's' : ''} (${fmtName})`;
      if (pageMeta && pageMeta.lines_per_page && pageMeta.lines_per_page < 900) {
        pageLinesBadge.textContent = `${pageMeta.lines_per_page} lines/page (gap ${lineGapSlider.value}x)`;
      } else {
        pageLinesBadge.textContent = `Continuous scroll`;
      }

      pageJumpSelect.innerHTML = `<option value="all">View All Pages (${numPages} Stacked)</option>`;
      for (let i = 1; i <= numPages; i++) {
        pageJumpSelect.innerHTML += `<option value="${i}">Page ${i} of ${numPages}</option>`;
      }
      pageJumpSelect.value = activePageNum === 0 ? 'all' : String(activePageNum);
    } else {
      pagePaginationBar.style.display = 'none';
    }
  }

  pageJumpSelect.addEventListener('change', (e) => {
    const val = e.target.value;
    if (val === 'all') {
      activePageNum = 0;
      svgStage.innerHTML = currentStackedSvg;
    } else {
      const idx = parseInt(val, 10);
      activePageNum = idx;
      if (currentPagesSvg[idx - 1]) {
        svgStage.innerHTML = currentPagesSvg[idx - 1];
      }
    }
  });

  btnPrevPage.addEventListener('click', () => {
    if (currentPagesSvg.length <= 1) return;
    if (activePageNum <= 1) {
      activePageNum = currentPagesSvg.length;
    } else {
      activePageNum--;
    }
    pageJumpSelect.value = String(activePageNum);
    svgStage.innerHTML = currentPagesSvg[activePageNum - 1];
  });

  btnNextPage.addEventListener('click', () => {
    if (currentPagesSvg.length <= 1) return;
    if (activePageNum === 0 || activePageNum >= currentPagesSvg.length) {
      activePageNum = 1;
    } else {
      activePageNum++;
    }
    pageJumpSelect.value = String(activePageNum);
    svgStage.innerHTML = currentPagesSvg[activePageNum - 1];
  });

  // --- Output View Switching ---
  viewTypeBtn.addEventListener('click', () => {
    viewTypeBtn.classList.add('active');
    viewSpecimenBtn.classList.remove('active');
    viewVariantsBtn.classList.remove('active');
    if (currentFontData) {
      renderedView.style.display = 'block';
      specimenView.style.display = 'none';
      variantsGalleryView.style.display = 'none';
      typingSection.style.display = 'flex';
      variationsHub.style.display = 'flex';
    }
  });

  viewSpecimenBtn.addEventListener('click', () => {
    viewSpecimenBtn.classList.add('active');
    viewTypeBtn.classList.remove('active');
    viewVariantsBtn.classList.remove('active');
    if (currentFontData) {
      renderedView.style.display = 'none';
      specimenView.style.display = 'block';
      variantsGalleryView.style.display = 'none';
    }
  });

  viewVariantsBtn.addEventListener('click', () => {
    viewVariantsBtn.classList.add('active');
    viewTypeBtn.classList.remove('active');
    viewSpecimenBtn.classList.remove('active');
    if (currentFontData) {
      renderedView.style.display = 'none';
      specimenView.style.display = 'none';
      variantsGalleryView.style.display = 'block';
    }
  });

  // --- Variations Presets ---
  presetNotebook.addEventListener('click', () => {
    presetNotebook.classList.add('active');
    presetCasual.classList.remove('active');
    presetUniform.classList.remove('active');

    varToggleLetterSpacing.checked = true;
    letterSpacingSlider.value = 0;
    letterSpacingVal.textContent = "0px (Natural Contact)";

    varToggleWordSpacing.checked = true;
    wordSpacingSlider.value = 1.25;
    wordSpacingVal.textContent = "1.25x (Clear Separation)";

    varToggleCollision.checked = true;

    varToggleWordGrouping.checked = true;
    wordGroupingSlider.value = 0.80;
    wordGroupingVal.textContent = "Tight (80%)";

    varToggleClustering.checked = true;
    clusteringSlider.value = 0.85;
    clusteringVal.textContent = "Tight";

    varToggleAlternates.checked = true;
    varToggleBaseline.checked = true;
    varToggleAngle.checked = true;
    varTogglePressure.checked = true;

    triggerProcessVariations();
  });

  presetCasual.addEventListener('click', () => {
    presetCasual.classList.add('active');
    presetNotebook.classList.remove('active');
    presetUniform.classList.remove('active');

    varToggleLetterSpacing.checked = true;
    letterSpacingSlider.value = 2;
    letterSpacingVal.textContent = "+2px (Relaxed)";

    varToggleWordSpacing.checked = true;
    wordSpacingSlider.value = 1.20;
    wordSpacingVal.textContent = "1.20x (Clear Separation)";

    varToggleCollision.checked = true;

    varToggleWordGrouping.checked = true;
    wordGroupingSlider.value = 0.88;
    wordGroupingVal.textContent = "Casual (88%)";

    varToggleClustering.checked = true;
    clusteringSlider.value = 0.55;
    clusteringVal.textContent = "Medium";

    varToggleAlternates.checked = true;
    varToggleBaseline.checked = true;
    varToggleAngle.checked = false;
    varTogglePressure.checked = false;

    triggerProcessVariations();
  });

  presetUniform.addEventListener('click', () => {
    presetUniform.classList.add('active');
    presetNotebook.classList.remove('active');
    presetCasual.classList.remove('active');

    varToggleLetterSpacing.checked = false;
    letterSpacingSlider.value = 4;
    letterSpacingVal.textContent = "+4px (Uniform Print)";

    varToggleWordSpacing.checked = true;
    wordSpacingSlider.value = 1.10;
    wordSpacingVal.textContent = "1.10x (Standard)";

    varToggleCollision.checked = false;

    varToggleWordGrouping.checked = false;
    wordGroupingSlider.value = 1.0;
    wordGroupingVal.textContent = "Off (100%)";

    varToggleClustering.checked = false;
    varToggleAlternates.checked = false;
    varToggleBaseline.checked = false;
    varToggleAngle.checked = false;
    varTogglePressure.checked = false;

    triggerProcessVariations();
  });

  // Letter Spacing Slider (High Magnitude Lower/Expand)
  letterSpacingSlider.addEventListener('input', (e) => {
    const val = parseFloat(e.target.value);
    if (val < -6) {
      letterSpacingVal.textContent = `${val}px (Ultra Compact / Tight)`;
    } else if (val < 0) {
      letterSpacingVal.textContent = `${val}px (Cursive Proximity)`;
    } else if (val === 0) {
      letterSpacingVal.textContent = `0px (Natural Contact)`;
    } else if (val <= 6) {
      letterSpacingVal.textContent = `+${val}px (Readable Spacing)`;
    } else {
      letterSpacingVal.textContent = `+${val}px (Expanded Spacing)`;
    }
    triggerProcessVariations();
  });

  // Word Spacing Slider (Gap between distinct words)
  wordSpacingSlider.addEventListener('input', (e) => {
    const val = parseFloat(e.target.value);
    if (val <= 0.8) {
      wordSpacingVal.textContent = `${val.toFixed(2)}x (Close Words)`;
    } else if (val <= 1.3) {
      wordSpacingVal.textContent = `${val.toFixed(2)}x (Clear Separation)`;
    } else {
      wordSpacingVal.textContent = `${val.toFixed(2)}x (Wide Word Gap)`;
    }
    triggerProcessVariations();
  });

  // Word Grouping Slider (Anti-isolation)
  wordGroupingSlider.addEventListener('input', (e) => {
    const val = parseFloat(e.target.value);
    const pct = Math.round(val * 100);
    if (val <= 0.75) {
      wordGroupingVal.textContent = `Ultra Tight (${pct}%)`;
    } else if (val <= 0.85) {
      wordGroupingVal.textContent = `Tight (${pct}%)`;
    } else {
      wordGroupingVal.textContent = `Relaxed (${pct}%)`;
    }
    triggerProcessVariations();
  });

  // Clustering slider
  clusteringSlider.addEventListener('input', (e) => {
    const val = parseFloat(e.target.value);
    if (val >= 0.75) {
      clusteringVal.textContent = "Tight (Notebook)";
    } else if (val >= 0.5) {
      clusteringVal.textContent = "Medium";
    } else {
      clusteringVal.textContent = "Subtle";
    }
    triggerProcessVariations();
  });

  // --- Process & Apply Variations to Output ---
  async function triggerProcessVariations() {
    if (!currentFontData) return;
    const text = typeSandboxInput.value;

    const letterSpacing = varToggleLetterSpacing && varToggleLetterSpacing.checked ? parseFloat(letterSpacingSlider.value) : 0.0;
    const wordSpacing = varToggleWordSpacing && varToggleWordSpacing.checked ? parseFloat(wordSpacingSlider.value) : 1.25;
    const preventCollision = varToggleCollision ? varToggleCollision.checked : true;

    const enableWordGrouping = varToggleWordGrouping ? varToggleWordGrouping.checked : true;
    const wordGroupingTightness = parseFloat(wordGroupingSlider.value);
    const enableClustering = varToggleClustering ? varToggleClustering.checked : true;
    const clusteringIntensity = parseFloat(clusteringSlider.value);
    const enableAlternates = varToggleAlternates ? varToggleAlternates.checked : true;
    const enableBaseline = varToggleBaseline ? varToggleBaseline.checked : true;
    const enableAngle = varToggleAngle ? varToggleAngle.checked : true;
    const enablePressure = varTogglePressure ? varTogglePressure.checked : true;

    btnApplyVariations.disabled = true;
    btnApplyVariations.innerHTML = '<span>⏳</span> Processing Variations...';

    try {
      const res = await fetch('/api/render-custom-font', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: text,
          paper: paperSelect.value,
          paper_format: paperFormatSelect.value,
          line_gap: parseFloat(lineGapSlider.value),
          size: parseInt(fontSizeSlider.value, 10),
          letter_spacing: letterSpacing,
          word_spacing: wordSpacing,
          prevent_collision: preventCollision,
          enable_word_grouping: enableWordGrouping,
          word_grouping_tightness: wordGroupingTightness,
          enable_letter_clustering: enableClustering,
          clustering_intensity: clusteringIntensity,
          enable_alternates: enableAlternates,
          enable_baseline_jitter: enableBaseline,
          enable_angle_jitter: enableAngle,
          enable_pressure_dynamics: enablePressure
        })
      });
      const d = await res.json();
      if (d.success) {
        currentStackedSvg = d.rendered_svg;
        currentPagesSvg = d.pages_svg || [d.rendered_svg];
        if (activePageNum === 0 || !currentPagesSvg[activePageNum - 1]) {
          svgStage.innerHTML = currentStackedSvg;
        } else {
          svgStage.innerHTML = currentPagesSvg[activePageNum - 1];
        }
        currentFontData.rendered_svg = d.rendered_svg;
        currentFontData.pages_svg = currentPagesSvg;
        updatePaginationUI(d.num_pages || 1, d.page_meta || {});
        updateVariationStatusText();
        showToast('Document re-rendered with page breaking! ✨');
      }
    } catch (err) {
      console.error("Variations processing error:", err);
    } finally {
      btnApplyVariations.disabled = false;
      btnApplyVariations.innerHTML = '<span>⚡</span> Process & Include Selected Variations in Output';
    }
  }

  btnApplyVariations.addEventListener('click', triggerProcessVariations);

  [varToggleLetterSpacing, varToggleWordSpacing, varToggleCollision, varToggleWordGrouping, varToggleClustering, varToggleAlternates, varToggleBaseline, varToggleAngle, varTogglePressure].forEach(cb => {
    if (cb) cb.addEventListener('change', updateVariationStatusText);
  });

  function updateVariationStatusText() {
    const count = [varToggleLetterSpacing, varToggleWordSpacing, varToggleWordGrouping, varToggleClustering, varToggleAlternates, varToggleBaseline, varToggleAngle, varTogglePressure]
      .filter(cb => cb && cb.checked).length;
    const noteTag = varToggleLetterSpacing && varToggleLetterSpacing.checked ? ` (Letter Spacing: ${letterSpacingSlider.value}px)` : "";
    variationStatusText.textContent = `✓ ${count} / 8 biological variations active${noteTag}`;
  }

  typeSandboxInput.addEventListener('input', () => {
    clearTimeout(typingDebounceTimer);
    typingDebounceTimer = setTimeout(triggerProcessVariations, 180);
  });

  paperSelect.addEventListener('change', triggerProcessVariations);
  paperFormatSelect.addEventListener('change', triggerProcessVariations);

  fontSizeSlider.addEventListener('input', (e) => {
    fontSizeVal.textContent = `${e.target.value}px`;
    clearTimeout(typingDebounceTimer);
    typingDebounceTimer = setTimeout(triggerProcessVariations, 180);
  });

  lineGapSlider.addEventListener('input', (e) => {
    lineGapVal.textContent = `${e.target.value}x`;
    clearTimeout(typingDebounceTimer);
    typingDebounceTimer = setTimeout(triggerProcessVariations, 180);
  });

  // --- Downloads ---
  btnDownloadFont.addEventListener('click', () => {
    if (!currentFontData || !currentFontData.svg_font_file) return;
    const blob = new Blob([currentFontData.svg_font_file], { type: 'image/svg+xml' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${currentFontData.font_name}.svg`;
    a.click();
    URL.revokeObjectURL(url);
    showToast(`Font file "${currentFontData.font_name}.svg" downloaded! 💾`);
  });

  btnDownloadSvg.addEventListener('click', () => {
    if (!currentFontData || !currentFontData.rendered_svg) return;
    const blob = new Blob([currentFontData.rendered_svg], { type: 'image/svg+xml' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${currentFontData.font_name}_notebook_document.svg`;
    a.click();
    URL.revokeObjectURL(url);
    showToast('Document SVG downloaded! 📐');
  });

  btnDownloadSpecimen.addEventListener('click', () => {
    if (!currentFontData || !currentFontData.specimen_svg) return;
    const blob = new Blob([currentFontData.specimen_svg], { type: 'image/svg+xml' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${currentFontData.font_name}_specimen_poster.svg`;
    a.click();
    URL.revokeObjectURL(url);
    showToast('Specimen poster downloaded! 📜');
  });

  function showToast(msg) {
    const toast = document.getElementById('toast');
    toast.textContent = msg;
    toast.classList.add('show');
    setTimeout(() => toast.classList.remove('show'), 3200);
  }

  // Initial setup
  selectCharacterByIndex(0);
});
