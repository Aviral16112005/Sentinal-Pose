/**
 * Sentinel-Pose — Gait Renderer
 * Renders real-time accelerometer waveform, step event markers,
 * and gait metric visualizations on a Canvas2D element.
 */

export class GaitRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.isVisible = true;

    // Waveform rendering config
    this.waveformColor = '#818cf8';       // indigo
    this.stepMarkerColor = '#34d399';     // green
    this.gridColor = 'rgba(255,255,255,0.06)';
    this.baselineColor = 'rgba(255,255,255,0.15)';
    this.textColor = 'rgba(255,255,255,0.5)';

    // Display window (how many data points to show)
    this.displayWindow = 180; // ~3 seconds at 60Hz

    // Amplitude scaling
    this.minY = 6;   // m/s² (bottom of chart)
    this.maxY = 14;  // m/s² (top of chart)

    this._resizeObserver = null;
    this._setupResize();
  }

  /**
   * Setup resize observer to keep canvas sized correctly
   */
  _setupResize() {
    this._resizeObserver = new ResizeObserver(() => {
      this._updateCanvasSize();
    });
    this._resizeObserver.observe(this.canvas.parentElement || this.canvas);
    this._updateCanvasSize();
  }

  _updateCanvasSize() {
    const parent = this.canvas.parentElement;
    if (parent) {
      const rect = parent.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      this.canvas.width = rect.width * dpr;
      this.canvas.height = rect.height * dpr;
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      this.canvas.style.width = rect.width + 'px';
      this.canvas.style.height = rect.height + 'px';
    }
  }

  /**
   * Main render function — draws the accelerometer waveform
   * @param {Array} magnitudeHistory - Array of { timestamp, value, deviation }
   * @param {Array} stepEvents - Array of { timestamp, peakMagnitude }
   */
  draw(magnitudeHistory, stepEvents) {
    if (!this.isVisible) return;

    const w = this.canvas.width / (window.devicePixelRatio || 1);
    const h = this.canvas.height / (window.devicePixelRatio || 1);

    // Clear
    this.ctx.clearRect(0, 0, w, h);

    if (!magnitudeHistory || magnitudeHistory.length < 2) {
      this._drawEmptyState(w, h);
      return;
    }

    // Get display slice
    const data = magnitudeHistory.slice(-this.displayWindow);
    if (data.length < 2) return;

    // Auto-scale Y axis based on data range
    this._autoScale(data);

    // Draw grid
    this._drawGrid(w, h);

    // Draw waveform
    this._drawWaveform(data, w, h);

    // Draw step markers
    this._drawStepMarkers(data, stepEvents, w, h);

    // Draw axis labels
    this._drawLabels(w, h);
  }

  /**
   * Auto-scale Y axis based on recent data
   */
  _autoScale(data) {
    const values = data.map(d => d.value);
    const min = Math.min(...values);
    const max = Math.max(...values);
    const range = max - min;
    const padding = Math.max(range * 0.2, 1.0);

    // Smooth the scale transitions
    const targetMin = min - padding;
    const targetMax = max + padding;
    this.minY = this.minY + 0.05 * (targetMin - this.minY);
    this.maxY = this.maxY + 0.05 * (targetMax - this.maxY);
  }

  /**
   * Draw background grid lines
   */
  _drawGrid(w, h) {
    this.ctx.strokeStyle = this.gridColor;
    this.ctx.lineWidth = 1;

    // Horizontal grid lines
    const numLines = 4;
    for (let i = 0; i <= numLines; i++) {
      const y = (i / numLines) * h;
      this.ctx.beginPath();
      this.ctx.moveTo(0, y);
      this.ctx.lineTo(w, y);
      this.ctx.stroke();
    }

    // Gravity baseline
    const gravityY = this._valueToY(9.81, h);
    this.ctx.strokeStyle = this.baselineColor;
    this.ctx.setLineDash([4, 4]);
    this.ctx.beginPath();
    this.ctx.moveTo(0, gravityY);
    this.ctx.lineTo(w, gravityY);
    this.ctx.stroke();
    this.ctx.setLineDash([]);

    // Label for gravity line
    this.ctx.fillStyle = this.textColor;
    this.ctx.font = '10px Inter, sans-serif';
    this.ctx.fillText('9.81 m/s²', 4, gravityY - 4);
  }

  /**
   * Draw the acceleration magnitude waveform
   */
  _drawWaveform(data, w, h) {
    const pointSpacing = w / (this.displayWindow - 1);

    // Create gradient for the waveform fill
    const gradient = this.ctx.createLinearGradient(0, 0, 0, h);
    gradient.addColorStop(0, 'rgba(129, 140, 248, 0.3)');
    gradient.addColorStop(1, 'rgba(129, 140, 248, 0.0)');

    // Draw filled area
    this.ctx.beginPath();
    this.ctx.moveTo(0, h);
    for (let i = 0; i < data.length; i++) {
      const x = (i / (this.displayWindow - 1)) * w + (w - data.length * pointSpacing);
      const y = this._valueToY(data[i].value, h);
      if (i === 0) {
        this.ctx.lineTo(Math.max(0, x), y);
      } else {
        this.ctx.lineTo(Math.max(0, x), y);
      }
    }
    this.ctx.lineTo(w, h);
    this.ctx.closePath();
    this.ctx.fillStyle = gradient;
    this.ctx.fill();

    // Draw line
    this.ctx.beginPath();
    this.ctx.strokeStyle = this.waveformColor;
    this.ctx.lineWidth = 2;
    this.ctx.lineJoin = 'round';
    this.ctx.lineCap = 'round';

    for (let i = 0; i < data.length; i++) {
      const x = (i / (this.displayWindow - 1)) * w + (w - data.length * pointSpacing);
      const y = this._valueToY(data[i].value, h);
      if (i === 0) {
        this.ctx.moveTo(Math.max(0, x), y);
      } else {
        this.ctx.lineTo(Math.max(0, x), y);
      }
    }
    this.ctx.stroke();
  }

  /**
   * Draw markers at each detected step
   */
  _drawStepMarkers(data, stepEvents, w, h) {
    if (!stepEvents || stepEvents.length === 0 || data.length === 0) return;

    const dataStartTime = data[0].timestamp;
    const dataEndTime = data[data.length - 1].timestamp;
    const timeRange = dataEndTime - dataStartTime;

    if (timeRange <= 0) return;

    for (const step of stepEvents) {
      if (step.timestamp < dataStartTime || step.timestamp > dataEndTime) continue;

      const relativeTime = (step.timestamp - dataStartTime) / timeRange;
      const x = relativeTime * w;

      // Vertical line at step
      this.ctx.strokeStyle = 'rgba(52, 211, 153, 0.4)';
      this.ctx.lineWidth = 1;
      this.ctx.setLineDash([3, 3]);
      this.ctx.beginPath();
      this.ctx.moveTo(x, 0);
      this.ctx.lineTo(x, h);
      this.ctx.stroke();
      this.ctx.setLineDash([]);

      // Step dot
      const stepY = this._valueToY(9.81 + step.peakMagnitude, h);
      this.ctx.fillStyle = this.stepMarkerColor;
      this.ctx.beginPath();
      this.ctx.arc(x, Math.max(4, stepY), 4, 0, Math.PI * 2);
      this.ctx.fill();

      // Glow
      this.ctx.fillStyle = 'rgba(52, 211, 153, 0.2)';
      this.ctx.beginPath();
      this.ctx.arc(x, Math.max(4, stepY), 8, 0, Math.PI * 2);
      this.ctx.fill();
    }
  }

  /**
   * Draw Y-axis labels
   */
  _drawLabels(w, h) {
    this.ctx.fillStyle = this.textColor;
    this.ctx.font = '9px Inter, sans-serif';
    this.ctx.textAlign = 'right';

    const numLabels = 4;
    for (let i = 0; i <= numLabels; i++) {
      const value = this.minY + (this.maxY - this.minY) * (1 - i / numLabels);
      const y = (i / numLabels) * h;
      this.ctx.fillText(value.toFixed(1), w - 4, y + 12);
    }
    this.ctx.textAlign = 'left';
  }

  /**
   * Draw empty state message
   */
  _drawEmptyState(w, h) {
    this.ctx.fillStyle = 'rgba(255,255,255,0.3)';
    this.ctx.font = '12px Inter, sans-serif';
    this.ctx.textAlign = 'center';
    this.ctx.fillText('Waiting for sensor data...', w / 2, h / 2);
    this.ctx.textAlign = 'left';
  }

  /**
   * Convert acceleration value to canvas Y coordinate
   */
  _valueToY(value, height) {
    const normalized = (value - this.minY) / (this.maxY - this.minY);
    return height * (1 - normalized);
  }

  /**
   * Set visibility
   */
  setVisible(visible) {
    this.isVisible = visible;
    if (!visible) {
      const w = this.canvas.width / (window.devicePixelRatio || 1);
      const h = this.canvas.height / (window.devicePixelRatio || 1);
      this.ctx.clearRect(0, 0, w, h);
    }
  }

  /**
   * Cleanup
   */
  destroy() {
    if (this._resizeObserver) {
      this._resizeObserver.disconnect();
    }
  }
}
