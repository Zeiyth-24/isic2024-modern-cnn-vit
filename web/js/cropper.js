export class SquareCropper {
  constructor(canvas, onChange) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.onChange = onChange;
    this.image = null;
    this.zoom = 1.0;
    this.offsetX = 0;
    this.offsetY = 0;
    this.isDragging = false;
    this.lastPointerX = 0;
    this.lastPointerY = 0;

    this._bindEvents();
    this.drawPlaceholder();
  }

  _bindEvents() {
    this.canvas.addEventListener("pointerdown", (e) => {
      if (!this.image) return;
      this.isDragging = true;
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;
      this.canvas.setPointerCapture(e.pointerId);
    });

    this.canvas.addEventListener("pointermove", (e) => {
      if (!this.isDragging || !this.image) return;
      const dx = e.clientX - this.lastPointerX;
      const dy = e.clientY - this.lastPointerY;
      this.lastPointerX = e.clientX;
      this.lastPointerY = e.clientY;
      this.offsetX += dx;
      this.offsetY += dy;
      this._clampOffsets();
      this.render();
    });

    const endDrag = () => {
      this.isDragging = false;
    };
    this.canvas.addEventListener("pointerup", endDrag);
    this.canvas.addEventListener("pointercancel", endDrag);

    this.canvas.addEventListener("keydown", (e) => {
      if (!this.image) return;
      const step = 8;
      if (e.key === "ArrowLeft") this.offsetX -= step;
      else if (e.key === "ArrowRight") this.offsetX += step;
      else if (e.key === "ArrowUp") this.offsetY -= step;
      else if (e.key === "ArrowDown") this.offsetY += step;
      else return;
      e.preventDefault();
      this._clampOffsets();
      this.render();
    });
  }

  setImage(img) {
    this.image = img;
    this.zoom = 1.0;
    this.offsetX = 0;
    this.offsetY = 0;
    this.render();
    if (this.onChange) this.onChange();
  }

  setZoom(zoomVal) {
    this.zoom = Math.max(1.0, Math.min(3.5, zoomVal));
    this._clampOffsets();
    this.render();
  }

  reset() {
    this.zoom = 1.0;
    this.offsetX = 0;
    this.offsetY = 0;
    this.render();
  }

  hasImage() {
    return Boolean(this.image);
  }

  _getDrawGeometry(targetSize) {
    const scaleBase = Math.max(
      targetSize / this.image.naturalWidth,
      targetSize / this.image.naturalHeight
    );
    const scale = scaleBase * this.zoom;
    const drawW = this.image.naturalWidth * scale;
    const drawH = this.image.naturalHeight * scale;
    const ratio = targetSize / this.canvas.width;
    const dx = (targetSize - drawW) / 2 + this.offsetX * ratio;
    const dy = (targetSize - drawH) / 2 + this.offsetY * ratio;
    return { dx, dy, drawW, drawH };
  }

  _clampOffsets() {
    if (!this.image) return;
    const size = this.canvas.width;
    const scaleBase = Math.max(
      size / this.image.naturalWidth,
      size / this.image.naturalHeight
    );
    const scale = scaleBase * this.zoom;
    const drawW = this.image.naturalWidth * scale;
    const drawH = this.image.naturalHeight * scale;
    const maxX = Math.max(0, (drawW - size) / 2);
    const maxY = Math.max(0, (drawH - size) / 2);
    this.offsetX = Math.max(-maxX, Math.min(maxX, this.offsetX));
    this.offsetY = Math.max(-maxY, Math.min(maxY, this.offsetY));
  }

  drawPlaceholder() {
    const w = this.canvas.width;
    const h = this.canvas.height;
    this.ctx.fillStyle = "#ECEAE3";
    this.ctx.fillRect(0, 0, w, h);
    this.ctx.strokeStyle = "#6B7278";
    this.ctx.lineWidth = 1.5;
    this.ctx.setLineDash([6, 6]);
    this.ctx.strokeRect(24, 24, w - 48, h - 48);
    this.ctx.setLineDash([]);
    this.ctx.fillStyle = "#4A5056";
    this.ctx.font = "600 14px sans-serif";
    this.ctx.textAlign = "center";
    this.ctx.fillText("Unggah foto bintik kulit", w / 2, h / 2 - 6);
    this.ctx.font = "12px sans-serif";
    this.ctx.fillText("lalu geser & zoom pas ke lesi", w / 2, h / 2 + 16);
  }

  render() {
    if (!this.image) {
      this.drawPlaceholder();
      return;
    }
    const size = this.canvas.width;
    this.ctx.clearRect(0, 0, size, size);
    const { dx, dy, drawW, drawH } = this._getDrawGeometry(size);
    this.ctx.drawImage(this.image, dx, dy, drawW, drawH);

    // Subtle framing reticle to guide lesion centering
    this.ctx.strokeStyle = "rgba(255, 255, 255, 0.78)";
    this.ctx.lineWidth = 1.5;
    this.ctx.strokeRect(size * 0.12, size * 0.12, size * 0.76, size * 0.76);
  }

  exportCroppedCanvas(outputSize = 224) {
    const outCanvas = document.createElement("canvas");
    outCanvas.width = outputSize;
    outCanvas.height = outputSize;
    const outCtx = outCanvas.getContext("2d");
    const { dx, dy, drawW, drawH } = this._getDrawGeometry(outputSize);
    outCtx.drawImage(this.image, dx, dy, drawW, drawH);
    return outCanvas;
  }
}

export function createCenterSquareCanvas(img, outputSize = 224) {
  const canvas = document.createElement("canvas");
  canvas.width = outputSize;
  canvas.height = outputSize;
  const ctx = canvas.getContext("2d");
  const scale = Math.max(outputSize / img.naturalWidth, outputSize / img.naturalHeight);
  const drawW = img.naturalWidth * scale;
  const drawH = img.naturalHeight * scale;
  const dx = (outputSize - drawW) / 2;
  const dy = (outputSize - drawH) / 2;
  ctx.drawImage(img, dx, dy, drawW, drawH);
  return canvas;
}
