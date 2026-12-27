/** Aspect-ratio video container sizing (no letterbox) and MJPEG stream resilience. */

export class VideoView {
  constructor(paneEl, stageEl, imgEl, canvasEl) {
    this._pane = paneEl;
    this._stage = stageEl;
    this._img = imgEl;
    this._canvas = canvasEl;
    this._aspect = 16 / 9;
    this._retryTimer = null;

    this._img.draggable = false;
    this._img.onerror = () => {
      clearTimeout(this._retryTimer);
      this._retryTimer = setTimeout(() => {
        this._img.src = `/video?t=${Date.now()}`;
      }, 1000);
    };

    this._ro = new ResizeObserver(() => this.resize());
    this._ro.observe(this._pane);
    this.resize();
  }

  refresh() {
    clearTimeout(this._retryTimer);
    this._img.src = `/video?t=${Date.now()}`;
  }

  stop() {
    clearTimeout(this._retryTimer);
    if (this._ro) {
      this._ro.disconnect();
      this._ro = null;
    }
  }

  updateFrameSize(fw, fh) {
    if (fw > 0 && fh > 0) {
      const next = fw / fh;
      if (Math.abs(next - this._aspect) > 0.005) {
        this._aspect = next;
        this.resize();
      }
    }
  }

  resize() {
    const pw = this._pane.clientWidth - 16;
    const ph = this._pane.clientHeight - 16;
    if (pw <= 0 || ph <= 0) return;

    let w = pw;
    let h = w / this._aspect;
    if (h > ph) {
      h = ph;
      w = h * this._aspect;
    }
    w = Math.max(160, Math.floor(w));
    h = Math.max(90, Math.floor(h));
    this._stage.style.width = `${w}px`;
    this._stage.style.height = `${h}px`;
    if (this._canvas.width !== w || this._canvas.height !== h) {
      this._canvas.width = w;
      this._canvas.height = h;
    }
  }
}
