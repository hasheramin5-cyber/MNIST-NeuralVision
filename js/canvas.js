class DrawingCanvas {
    constructor(canvasElement) {
        this.canvas = canvasElement;
        this.ctx = canvasElement.getContext('2d');

        // Internal resolution is 28x28 grid
        this.gridSize = 28;
        this.pixels = new Float32Array(784);

        // Canvas resolution setup
        this.canvas.width = 280;
        this.canvas.height = 280;
        this.cellSize = this.canvas.width / this.gridSize;

        this.drawing = false;
        this.brushSize = 2;
        this.lastPos = null;
        this.dirty = false;

        this._bindEvents();
        this.render();
    }

    _bindEvents() {
        const getPos = (e) => {
            const rect = this.canvas.getBoundingClientRect();
            const scaleX = this.canvas.width / rect.width;
            const scaleY = this.canvas.height / rect.height;
            let clientX, clientY;
            if (e.touches && e.touches.length > 0) {
                clientX = e.touches[0].clientX;
                clientY = e.touches[0].clientY;
            } else {
                clientX = e.clientX;
                clientY = e.clientY;
            }
            return {
                x: (clientX - rect.left) * scaleX / this.cellSize,
                y: (clientY - rect.top) * scaleY / this.cellSize,
            };
        };

        const startDraw = (e) => {
            e.preventDefault();
            this.drawing = true;
            this.lastPos = getPos(e);
            this._paint(this.lastPos.x, this.lastPos.y);
        };

        const moveDraw = (e) => {
            e.preventDefault();
            if (!this.drawing) return;
            const pos = getPos(e);
            this._interpolate(this.lastPos, pos);
            this.lastPos = pos;
        };

        const endDraw = (e) => {
            if (e.cancelable) e.preventDefault();
            this.drawing = false;
            this.lastPos = null;
        };

        this.canvas.addEventListener('mousedown', startDraw);
        this.canvas.addEventListener('mousemove', moveDraw);
        this.canvas.addEventListener('mouseup', endDraw);
        this.canvas.addEventListener('mouseleave', endDraw);

        this.canvas.addEventListener('touchstart', startDraw, { passive: false });
        this.canvas.addEventListener('touchmove', moveDraw, { passive: false });
        this.canvas.addEventListener('touchend', endDraw);
    }

    _interpolate(from, to) {
        const dx = to.x - from.x;
        const dy = to.y - from.y;
        const dist = Math.sqrt(dx * dx + dy * dy);
        const steps = Math.max(1, Math.ceil(dist * 2));
        for (let i = 0; i <= steps; i++) {
            const t = i / steps;
            this._paint(from.x + dx * t, from.y + dy * t);
        }
    }

    _paint(cx, cy) {
        const r = this.brushSize;
        const minX = Math.floor(cx - r);
        const maxX = Math.ceil(cx + r);
        const minY = Math.floor(cy - r);
        const maxY = Math.ceil(cy + r);

        for (let y = minY; y <= maxY; y++) {
            for (let x = minX; x <= maxX; x++) {
                if (x < 0 || x >= 28 || y < 0 || y >= 28) continue;
                const dx = x + 0.5 - cx;
                const dy = y + 0.5 - cy;
                const dist = Math.sqrt(dx * dx + dy * dy);
                if (dist < r) {
                    const intensity = Math.max(0, 1 - dist / r);
                    const idx = y * 28 + x;
                    this.pixels[idx] = Math.min(1, this.pixels[idx] + intensity * 0.85);
                }
            }
        }
        this.dirty = true;
    }

    getPixels() {
        // 1. Find bounding box of drawn pixels
        let minX = 28, maxX = -1, minY = 28, maxY = -1;
        let hasPixels = false;

        for (let y = 0; y < 28; y++) {
            for (let x = 0; x < 28; x++) {
                if (this.pixels[y * 28 + x] > 0.02) {
                    if (x < minX) minX = x;
                    if (x > maxX) maxX = x;
                    if (y < minY) minY = y;
                    if (y > maxY) maxY = y;
                    hasPixels = true;
                }
            }
        }

        if (!hasPixels) {
            return new Float32Array(784);
        }

        const bboxWidth = maxX - minX + 1;
        const bboxHeight = maxY - minY + 1;

        // 2. Scale bounding box so max dimension is 20px (matching MNIST 20x20 box standard)
        const targetSize = 20;
        const scale = targetSize / Math.max(bboxWidth, bboxHeight);

        const scaledWidth = Math.max(1, Math.round(bboxWidth * scale));
        const scaledHeight = Math.max(1, Math.round(bboxHeight * scale));

        const scaledBuffer = new Float32Array(784);
        const startX = Math.floor((28 - scaledWidth) / 2);
        const startY = Math.floor((28 - scaledHeight) / 2);

        for (let sy = 0; sy < scaledHeight; sy++) {
            for (let sx = 0; sx < scaledWidth; sx++) {
                const srcX = minX + sx / scale;
                const srcY = minY + sy / scale;

                const ix = Math.floor(srcX);
                const iy = Math.floor(srcY);

                if (ix >= 0 && ix < 28 && iy >= 0 && iy < 28) {
                    const fx = srcX - ix;
                    const fy = srcY - iy;

                    const topL = this.pixels[iy * 28 + ix];
                    const topR = (ix + 1 < 28) ? this.pixels[iy * 28 + ix + 1] : 0;
                    const botL = (iy + 1 < 28) ? this.pixels[(iy + 1) * 28 + ix] : 0;
                    const botR = (ix + 1 < 28 && iy + 1 < 28) ? this.pixels[(iy + 1) * 28 + ix + 1] : 0;

                    const val = (1 - fx) * (1 - fy) * topL + fx * (1 - fy) * topR + (1 - fx) * fy * botL + fx * fy * botR;
                    const targetX = startX + sx;
                    const targetY = startY + sy;

                    if (targetX >= 0 && targetX < 28 && targetY >= 0 && targetY < 28) {
                        scaledBuffer[targetY * 28 + targetX] = val;
                    }
                }
            }
        }

        // 3. Shift by Center of Mass to exact center (13.5, 13.5)
        const centered = new Float32Array(784);
        let totalMass = 0, comX = 0, comY = 0;

        for (let y = 0; y < 28; y++) {
            for (let x = 0; x < 28; x++) {
                const v = scaledBuffer[y * 28 + x];
                totalMass += v;
                comX += x * v;
                comY += y * v;
            }
        }

        if (totalMass > 0) {
            const shiftX = Math.round(13.5 - comX / totalMass);
            const shiftY = Math.round(13.5 - comY / totalMass);

            for (let y = 0; y < 28; y++) {
                for (let x = 0; x < 28; x++) {
                    const srcX = x - shiftX;
                    const srcY = y - shiftY;
                    if (srcX >= 0 && srcX < 28 && srcY >= 0 && srcY < 28) {
                        centered[y * 28 + x] = scaledBuffer[srcY * 28 + srcX];
                    }
                }
            }
        }

        // 4. Light 3x3 Gaussian smoothing
        const blurred = new Float32Array(784);
        const kernel = [
            [1, 2, 1],
            [2, 4, 2],
            [1, 2, 1],
        ];
        const kSum = 16;

        for (let y = 0; y < 28; y++) {
            for (let x = 0; x < 28; x++) {
                let sum = 0;
                for (let ky = -1; ky <= 1; ky++) {
                    for (let kx = -1; kx <= 1; kx++) {
                        const py = Math.min(27, Math.max(0, y + ky));
                        const px = Math.min(27, Math.max(0, x + kx));
                        sum += centered[py * 28 + px] * kernel[ky + 1][kx + 1];
                    }
                }
                blurred[y * 28 + x] = sum / kSum;
            }
        }

        return blurred;
    }

    clear() {
        this.pixels.fill(0);
        this.dirty = true;
    }

    isEmpty() {
        for (let i = 0; i < 784; i++) {
            if (this.pixels[i] > 0.01) return false;
        }
        return true;
    }

    render() {
        const ctx = this.ctx;
        const cs = this.cellSize;

        ctx.fillStyle = '#0b0f19';
        ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);

        // Draw pixel grid lines
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.04)';
        ctx.lineWidth = 0.5;
        for (let i = 0; i <= 28; i++) {
            ctx.beginPath();
            ctx.moveTo(i * cs, 0);
            ctx.lineTo(i * cs, this.canvas.height);
            ctx.stroke();
            ctx.beginPath();
            ctx.moveTo(0, i * cs);
            ctx.lineTo(this.canvas.width, i * cs);
            ctx.stroke();
        }

        // Draw user drawn pixels
        for (let y = 0; y < 28; y++) {
            for (let x = 0; x < 28; x++) {
                const v = this.pixels[y * 28 + x];
                if (v > 0.01) {
                    const brightness = Math.floor(v * 255);
                    ctx.fillStyle = `rgb(${brightness}, ${brightness}, ${brightness})`;
                    ctx.fillRect(x * cs, y * cs, cs, cs);
                }
            }
        }
    }

    setBrushSize(size) {
        this.brushSize = size;
    }
}

