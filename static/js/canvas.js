/**
 * Interactive Drawing Canvas with Smooth Stroke Smoothing, Touch/Stylus Support,
 * Undo Stack, and Pen/Eraser Tools.
 */

class DrawingCanvas {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    this.ctx = this.canvas.getContext('2d');
    this.isDrawing = false;
    this.currentTool = 'pen'; // 'pen' or 'eraser'
    this.penSize = 6;
    this.strokeColor = '#000000';
    this.history = [];
    this.points = [];

    this.initCanvas();
    this.bindEvents();
  }

  initCanvas() {
    // Fill background with white
    this.ctx.fillStyle = '#ffffff';
    this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
    this.saveState();
  }

  saveState() {
    if (this.history.length > 20) {
      this.history.shift();
    }
    this.history.push(this.ctx.getImageData(0, 0, this.canvas.width, this.canvas.height));
  }

  undo() {
    if (this.history.length > 1) {
      this.history.pop();
      const prevState = this.history[this.history.length - 1];
      this.ctx.putImageData(prevState, 0, 0);
    } else if (this.history.length === 1) {
      this.clear();
    }
  }

  clear() {
    this.ctx.fillStyle = '#ffffff';
    this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
    this.saveState();
    const watermark = document.querySelector('.canvas-watermark');
    if (watermark) watermark.style.display = 'block';
  }

  setTool(tool) {
    this.currentTool = tool;
  }

  setPenSize(size) {
    this.penSize = size;
  }

  getPointerPos(e) {
    const rect = this.canvas.getBoundingClientRect();
    const scaleX = this.canvas.width / rect.width;
    const scaleY = this.canvas.height / rect.height;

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

  startDrawing(e) {
    e.preventDefault();
    this.isDrawing = true;
    this.points = [this.getPointerPos(e)];

    const watermark = document.querySelector('.canvas-watermark');
    if (watermark) watermark.style.display = 'none';
  }

  draw(e) {
    if (!this.isDrawing) return;
    e.preventDefault();

    const pt = this.getPointerPos(e);
    this.points.push(pt);

    this.ctx.lineWidth = this.penSize;
    this.ctx.lineCap = 'round';
    this.ctx.lineJoin = 'round';

    if (this.currentTool === 'eraser') {
      this.ctx.strokeStyle = '#ffffff';
      this.ctx.lineWidth = this.penSize * 3;
    } else {
      this.ctx.strokeStyle = this.strokeColor;
    }

    if (this.points.length > 2) {
      const p1 = this.points[this.points.length - 3];
      const p2 = this.points[this.points.length - 2];
      const p3 = this.points[this.points.length - 1];

      const mid1 = { x: (p1.x + p2.x) / 2, y: (p1.y + p2.y) / 2 };
      const mid2 = { x: (p2.x + p3.x) / 2, y: (p2.y + p3.y) / 2 };

      this.ctx.beginPath();
      this.ctx.moveTo(mid1.x, mid1.y);
      this.ctx.quadraticCurveTo(p2.x, p2.y, mid2.x, mid2.y);
      this.ctx.stroke();
    } else if (this.points.length === 2) {
      this.ctx.beginPath();
      this.ctx.moveTo(this.points[0].x, this.points[0].y);
      this.ctx.lineTo(this.points[1].x, this.points[1].y);
      this.ctx.stroke();
    }
  }

  stopDrawing(e) {
    if (!this.isDrawing) return;
    this.isDrawing = false;
    this.points = [];
    this.saveState();
  }

  bindEvents() {
    // Mouse Events
    this.canvas.addEventListener('mousedown', (e) => this.startDrawing(e));
    this.canvas.addEventListener('mousemove', (e) => this.draw(e));
    window.addEventListener('mouseup', (e) => this.stopDrawing(e));

    // Touch Events
    this.canvas.addEventListener('touchstart', (e) => this.startDrawing(e), { passive: false });
    this.canvas.addEventListener('touchmove', (e) => this.draw(e), { passive: false });
    this.canvas.addEventListener('touchend', (e) => this.stopDrawing(e));

    // Prevent default scrolling on canvas
    this.canvas.addEventListener('touchcancel', (e) => this.stopDrawing(e));
  }

  getImageDataURL() {
    return this.canvas.toDataURL('image/png');
  }

  isEmpty() {
    // Check if canvas is entirely white
    const imgData = this.ctx.getImageData(0, 0, this.canvas.width, this.canvas.height);
    const data = imgData.data;
    for (let i = 0; i < data.length; i += 4) {
      // If any non-white pixel
      if (data[i] < 240 || data[i+1] < 240 || data[i+2] < 240) {
        return false;
      }
    }
    return true;
  }
}
