/** Mouse (click, ROI drag >=10px, ring handle, wheel) + single capture-phase keyboard handler. */

import { clampRadius, clientToFrame, frameToCanvas } from "./util/geom.js";
import { qtKeyToCode } from "./util/keymap.js";

export function isTypingTarget(el) {
  if (!el) return false;
  const tag = (el.tagName || "").toUpperCase();
  if (tag === "TEXTAREA" || tag === "SELECT") return true;
  if (tag === "INPUT") {
    const t = (el.type || "").toLowerCase();
    return t === "text" || t === "number" || t === "search" || t === "password";
  }
  return Boolean(el.isContentEditable);
}

export function createKeyHandler(getBindings, actions) {
  return function onKeyDown(ev) {
    const b = getBindings();
    const escCode = qtKeyToCode(b.emergency_stop || "Escape") || "Escape";
    const toggleCode = qtKeyToCode(b.toggle_tracking || "Space") || "Space";
    const bmCode = qtKeyToCode(b.blackbox_bookmark || "G") || "KeyG";

    if (ev.code === escCode) {
      ev.preventDefault();
      ev.stopPropagation();
      actions.onEmergencyStop();
      return;
    }

    if (b.capturingKey || isTypingTarget(ev.target)) {
      return;
    }

    if (ev.code === toggleCode) {
      ev.preventDefault();
      ev.stopPropagation();
      if (!ev.repeat) actions.onToggleTracking();
      return;
    }

    if (ev.code === bmCode) {
      ev.preventDefault();
      ev.stopPropagation();
      if (!ev.repeat) actions.onBlackboxBookmark();
      return;
    }

  };
}

export class InputController {
  constructor(canvasEl, store, ws) {
    this._canvas = canvasEl;
    this._store = store;
    this._ws = ws;
    this._dragMode = null; // null | "roi" | "handle"
    this._dragSide = null;
    this._startClient = null;
    this._startCss = null;

    this._onKeyDown = createKeyHandler(
      () => {
        const keys = (this._store.state && this._store.state.keys) || {};
        return {
          emergency_stop: keys.emergency_stop || "Escape",
          toggle_tracking: keys.toggle_tracking || "Space",
          blackbox_bookmark: keys.blackbox_bookmark || "G",
          capturingKey: Boolean(document.body.dataset.capturingKey === "1"),
        };
      },
      {
        onEmergencyStop: () => this._ws.sendCommand("emergency_stop", {}),
        onToggleTracking: () => this._ws.sendCommand("toggle_tracking", {}),
        onBlackboxBookmark: () => this._ws.sendCommand("blackbox_bookmark", {}),
      }
    );

    window.addEventListener("keydown", this._onKeyDown, true);
    this._wirePointer();
  }

  _wirePointer() {
    this._lastRadiusSendAt = 0;

    this._canvas.addEventListener("pointerdown", (ev) => {
      if (ev.pointerType === "mouse" && ev.button !== 0) return;
      const s = this._store.state;
      if (!s || s.frame_w <= 0 || s.frame_h <= 0) return;
      const rect = this._canvas.getBoundingClientRect();
      const cssX = ev.clientX - rect.left;
      const cssY = ev.clientY - rect.top;

      // Check ring drag handles first
      const handleSide = this._hitRingHandle(cssX, cssY, rect, s);
      if (handleSide) {
        this._dragMode = "handle";
        this._dragSide = handleSide;
        if (this._canvas.setPointerCapture) {
          try { this._canvas.setPointerCapture(ev.pointerId); } catch (_e) {}
        }
        return;
      }

      this._dragMode = "roi";
      this._startClient = { x: ev.clientX, y: ev.clientY };
      this._startCss = { x: cssX, y: cssY };
      if (this._canvas.setPointerCapture) {
        try { this._canvas.setPointerCapture(ev.pointerId); } catch (_e) {}
      }
    });

    window.addEventListener("pointermove", (ev) => {
      if (!this._dragMode) return;
      const s = this._store.state;
      if (!s || s.frame_w <= 0 || s.frame_h <= 0) return;
      const rect = this._canvas.getBoundingClientRect();

      if (this._dragMode === "handle" && this._dragSide) {
        const now = performance.now();
        if (now - this._lastRadiusSendAt < 40) return;
        this._lastRadiusSendAt = now;
        const pt = clientToFrame(ev.clientX, ev.clientY, rect, s.frame_w, s.frame_h);
        if (!pt) return;
        const center = this._dragSide === "LEFT" ? s.joystick.left.center : s.joystick.right.center;
        if (!center) return;
        const dist = Math.hypot(pt.fx - center[0], pt.fy - center[1]);
        const rad = clampRadius(dist, s.joystick.min_radius_px, s.joystick.max_radius_px);
        this._ws.sendCommand("set_joystick_radius", { side: this._dragSide, radius_px: rad });
        return;
      }

      if (this._dragMode === "roi" && this._startClient && this._startCss) {
        const dx = ev.clientX - this._startClient.x;
        const dy = ev.clientY - this._startClient.y;
        if (Math.hypot(dx, dy) >= 10) {
          this._store.setRoiDraft({
            x1: this._startCss.x,
            y1: this._startCss.y,
            x2: ev.clientX - rect.left,
            y2: ev.clientY - rect.top,
          });
        }
      }
    });

    const endPointer = (ev) => {
      if (!this._dragMode) return;
      const mode = this._dragMode;
      const startClient = this._startClient;
      this._dragMode = null;
      this._dragSide = null;
      this._startClient = null;
      this._startCss = null;
      this._store.setRoiDraft(null);

      if (ev.type === "pointercancel" || mode !== "roi" || !startClient) return;
      const s = this._store.state;
      if (!s || s.frame_w <= 0 || s.frame_h <= 0) return;
      const rect = this._canvas.getBoundingClientRect();
      const dist = Math.hypot(ev.clientX - startClient.x, ev.clientY - startClient.y);
      if (dist >= 10) {
        const p1 = clientToFrame(startClient.x, startClient.y, rect, s.frame_w, s.frame_h);
        const p2 = clientToFrame(ev.clientX, ev.clientY, rect, s.frame_w, s.frame_h);
        if (p1 && p2) {
          this._ws.sendCommand("roi_select", {
            x1: p1.fx,
            y1: p1.fy,
            x2: p2.fx,
            y2: p2.fy,
            fw: s.frame_w,
            fh: s.frame_h,
          });
        }
      } else {
        const pt = clientToFrame(ev.clientX, ev.clientY, rect, s.frame_w, s.frame_h);
        if (pt) {
          this._ws.sendCommand("canvas_click", {
            fx: pt.fx,
            fy: pt.fy,
            fw: s.frame_w,
            fh: s.frame_h,
          });
        }
      }
    };

    window.addEventListener("pointerup", endPointer);
    window.addEventListener("pointercancel", endPointer);

    this._canvas.addEventListener(
      "wheel",
      (ev) => {
        const s = this._store.state;
        if (!s || s.frame_w <= 0 || s.frame_h <= 0 || !s.joystick) return;
        const rect = this._canvas.getBoundingClientRect();
        const pt = clientToFrame(ev.clientX, ev.clientY, rect, s.frame_w, s.frame_h);
        if (!pt) return;
        const nearSide = this._findNearRing(pt.fx, pt.fy, s);
        if (!nearSide) return;
        ev.preventDefault();
        const cur = nearSide === "LEFT" ? s.joystick.left.radius_px : s.joystick.right.radius_px;
        const delta = ev.deltaY < 0 ? 4 : -4;
        const next = clampRadius(cur + delta, s.joystick.min_radius_px, s.joystick.max_radius_px);
        this._ws.sendCommand("set_joystick_radius", { side: nearSide, radius_px: next });
      },
      { passive: false }
    );
  }

  _hitRingHandle(cssX, cssY, rect, s) {
    if (!s.joystick) return null;
    for (const [side, j] of [["RIGHT", s.joystick.right], ["LEFT", s.joystick.left]]) {
      if (!j.center || (side === "LEFT" && !j.enabled)) continue;
      const p = frameToCanvas(j.center[0], j.center[1], rect.width, rect.height, s.frame_w, s.frame_h);
      const r = (j.radius_px / s.frame_h) * rect.height;
      if (Math.hypot(cssX - (p.x + r), cssY - p.y) <= 10) return side;
    }
    return null;
  }

  _findNearRing(fx, fy, s) {
    for (const [side, j] of [["RIGHT", s.joystick.right], ["LEFT", s.joystick.left]]) {
      if (!j.center || (side === "LEFT" && !j.enabled)) continue;
      if (Math.hypot(fx - j.center[0], fy - j.center[1]) <= j.radius_px + 28) return side;
    }
    return null;
  }
}
