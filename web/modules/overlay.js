/** RequestAnimationFrame HUD overlay renderer matching ui/video_canvas.py. */

import { frameToCanvas } from "./util/geom.js";

export class OverlayRenderer {
  constructor(canvasEl, store) {
    this._canvas = canvasEl;
    this._ctx = canvasEl.getContext("2d");
    this._store = store;
    this._rafId = 0;
    this._prevLockedId = null;
    this._lockFlashUntil = 0;
    this._dirty = true;
    this._lastCw = 0;
    this._lastCh = 0;
    this._store.subscribe(() => { this._dirty = true; });
  }

  markDirty() {
    this._dirty = true;
  }

  start() {
    const loop = (now) => {
      const cw = this._canvas.width;
      const ch = this._canvas.height;
      const s = this._store.state;
      const hasAnim = Boolean(
        this._store.roiDraft ||
        (s && (
          s.locked_target_id !== null ||
          s.manual_active ||
          (s.rth && (s.rth.active || s.rth.pilot_capture_mode)) ||
          now < this._lockFlashUntil
        ))
      );
      if (this._dirty || hasAnim || cw !== this._lastCw || ch !== this._lastCh) {
        this._dirty = false;
        this._lastCw = cw;
        this._lastCh = ch;
        this._draw(now);
      }
      this._rafId = requestAnimationFrame(loop);
    };
    this._rafId = requestAnimationFrame(loop);
  }

  stop() {
    cancelAnimationFrame(this._rafId);
  }

  _draw(nowMs) {
    const ctx = this._ctx;
    const cw = this._canvas.width;
    const ch = this._canvas.height;
    if (!ctx || cw <= 0 || ch <= 0) return;
    ctx.clearRect(0, 0, cw, ch);

    const s = this._store.state;
    const disconnected = this._store.connStatus === "disconnected";

    if (!s || s.frame_w <= 0 || s.frame_h <= 0) {
      this._drawWaitingCard(ctx, cw, ch);
      if (disconnected) {
        this._drawCriticalOverlay(
          ctx,
          cw,
          ch,
          "Bağlantı koptu. Dron sabitlenmiş olmalı; DualSense ile kontrolü doğrulayın."
        );
      }
      return;
    }

    const fw = s.frame_w;
    const fh = s.frame_h;

    if (s.locked_target_id !== null && s.locked_target_id !== this._prevLockedId) {
      this._lockFlashUntil = nowMs + 280;
    }
    this._prevLockedId = s.locked_target_id;

    // 1. Detections with corner brackets
    const rthMatchedId = s.rth && s.rth.active ? s.rth.matched_track_id : null;
    for (const det of s.detections || []) {
      const [x1, y1, x2, y2] = det.bbox;
      const p1 = frameToCanvas(x1, y1, cw, ch, fw, fh);
      const p2 = frameToCanvas(x2, y2, cw, ch, fw, fh);
      const bw = p2.x - p1.x;
      const bh = p2.y - p1.y;
      const isLocked = det.track_id === s.locked_target_id;
      const isRthMatch = rthMatchedId !== null && det.track_id === rthMatchedId;
      const isVisualFb = isLocked && s.track_state === "VISUAL_FALLBACK";

      let color = "rgba(161, 161, 170, 0.78)";
      let lw = 1.5;
      if (isRthMatch) {
        color = "#30D158";
        lw = 2.6;
      } else if (isLocked) {
        if (isVisualFb) {
          color = "#FF9F0A";
          lw = 2.5;
        } else {
          const pulse = 0.75 + 0.25 * Math.sin(nowMs * 0.01);
          color = `rgba(10, 132, 255, ${pulse.toFixed(2)})`;
          lw = 2.5;
        }
      }

      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = lw;
      if (isVisualFb) ctx.setLineDash([6, 4]);
      const arm = Math.max(8, Math.min(20, Math.min(bw, bh) * 0.25));
      this._drawCornerBrackets(ctx, p1.x, p1.y, bw, bh, arm);

      if (isLocked && nowMs < this._lockFlashUntil) {
        const prog = 1 - (this._lockFlashUntil - nowMs) / 280;
        const pad = prog * 18;
        ctx.strokeStyle = `rgba(10, 132, 255, ${(1 - prog).toFixed(2)})`;
        ctx.strokeRect(p1.x - pad, p1.y - pad, bw + pad * 2, bh + pad * 2);
      }

      if (isLocked) {
        const cx = p1.x + bw * 0.5;
        const cy = p1.y + bh * 0.5;
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.moveTo(cx - 8, cy);
        ctx.lineTo(cx + 8, cy);
        ctx.moveTo(cx, cy - 8);
        ctx.lineTo(cx, cy + 8);
        ctx.stroke();
        if (s.tracking_active) {
          ctx.save();
          ctx.strokeStyle = "rgba(10, 132, 255, 0.45)";
          ctx.lineWidth = 1;
          ctx.setLineDash([4, 4]);
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(cw * 0.5, ch * 0.5);
          ctx.stroke();
          ctx.restore();
        }
      }

      const idStr = String(det.track_id).padStart(2, "0");
      const lblText = det.label === "ROI" ? "ROI" : `ID ${idStr} • ${det.label} • %${Math.round(det.conf * 100)}`;
      ctx.font = "600 11px Menlo, Consolas, monospace";
      const tw = ctx.measureText(lblText).width + 10;
      ctx.fillStyle = isLocked ? "rgba(10, 132, 255, 0.9)" : "rgba(20, 22, 26, 0.82)";
      ctx.fillRect(p1.x, Math.max(0, p1.y - 20), tw, 18);
      ctx.fillStyle = "#F5F5F7";
      ctx.fillText(lblText, p1.x + 5, Math.max(13, p1.y - 7));
      ctx.restore();
    }

    // 1b. Subtle center crosshair (50%, 50%) during active tracking
    if (s.tracking_active) {
      const fcx = cw * 0.5;
      const fcy = ch * 0.5;
      ctx.save();
      ctx.strokeStyle = "rgba(255, 255, 255, 0.42)";
      ctx.lineWidth = 1;
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.moveTo(fcx - 12, fcy);
      ctx.lineTo(fcx - 3, fcy);
      ctx.moveTo(fcx + 3, fcy);
      ctx.lineTo(fcx + 12, fcy);
      ctx.moveTo(fcx, fcy - 12);
      ctx.lineTo(fcx, fcy - 3);
      ctx.moveTo(fcx, fcy + 3);
      ctx.lineTo(fcx, fcy + 12);
      ctx.stroke();
      ctx.restore();
    }

    // 2. Coasting point
    if (s.coasting_point) {
      const cp = frameToCanvas(s.coasting_point[0], s.coasting_point[1], cw, ch, fw, fh);
      ctx.save();
      ctx.strokeStyle = "#FFD60A";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(cp.x, cp.y, 10, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    // 3. Ghost & calibrated joystick rings
    const showGhost = s.step === 2 || Boolean(s.calibrating_side);
    if (showGhost && s.joystick) {
      this._drawRing(ctx, s.joystick.ghost_right, s.joystick.right.radius_px, cw, ch, fw, fh, "rgba(10, 132, 255, 0.35)", true, false);
      if (s.joystick.left.enabled) {
        this._drawRing(ctx, s.joystick.ghost_left, s.joystick.left.radius_px, cw, ch, fw, fh, "rgba(48, 209, 88, 0.35)", true, false);
      }
    }
    if (s.joystick) {
      if (s.joystick.right.center) {
        this._drawRing(ctx, s.joystick.right.center, s.joystick.right.radius_px, cw, ch, fw, fh, "#0A84FF", false, true);
      }
      if (s.joystick.left.center && s.joystick.left.enabled) {
        this._drawRing(ctx, s.joystick.left.center, s.joystick.left.radius_px, cw, ch, fw, fh, "#30D158", false, true);
      }
    }

    // 4. ADB touch dots
    if (s.pd && s.pd.right_xy) {
      this._drawTouchDot(ctx, s.pd.right_xy, cw, ch, fw, fh, "#FF9F0A");
    }
    if (s.pd && s.pd.left_xy) {
      this._drawTouchDot(ctx, s.pd.left_xy, cw, ch, fw, fh, "#30D158");
    }

    // 5. DualSense manual stick indicators
    if (s.manual_active && s.dualsense && s.joystick) {
      if (s.joystick.right.center) {
        const rx = s.joystick.right.center[0] + s.dualsense.rx * s.joystick.right.radius_px;
        const ry = s.joystick.right.center[1] + s.dualsense.ry * s.joystick.right.radius_px;
        this._drawTouchDot(ctx, [rx, ry], cw, ch, fw, fh, "#FFD60A");
      }
      if (s.joystick.left.center) {
        const lx = s.joystick.left.center[0] + s.dualsense.lx * s.joystick.left.radius_px;
        const ly = s.joystick.left.center[1] + s.dualsense.ly * s.joystick.left.radius_px;
        this._drawTouchDot(ctx, [lx, ly], cw, ch, fw, fh, "#FFD60A");
      }
    }

    // 6. Live ROI draft rectangle & Pilot Capture candidate highlight
    if (s.rth && s.rth.pilot_capture_mode && Array.isArray(s.rth.pilot_candidate_bbox)) {
      const [px1, py1, px2, py2] = s.rth.pilot_candidate_bbox;
      const pp1 = frameToCanvas(px1, py1, cw, ch, fw, fh);
      const pp2 = frameToCanvas(px2, py2, cw, ch, fw, fh);
      ctx.save();
      ctx.strokeStyle = "#30D158";
      ctx.lineWidth = 2.4;
      ctx.setLineDash([6, 4]);
      ctx.strokeRect(pp1.x, pp1.y, pp2.x - pp1.x, pp2.y - pp1.y);
      ctx.setLineDash([]);
      ctx.fillStyle = "rgba(48, 209, 88, 0.9)";
      ctx.font = "600 11px -apple-system, BlinkMacSystemFont, sans-serif";
      ctx.fillText("PİLOT ADAYI", pp1.x + 4, Math.max(14, pp1.y - 6));
      ctx.restore();
    }

    if (this._store.roiDraft) {
      const { x1, y1, x2, y2 } = this._store.roiDraft;
      ctx.save();
      ctx.strokeStyle = "#0A84FF";
      ctx.fillStyle = "rgba(10, 132, 255, 0.16)";
      ctx.lineWidth = 2;
      const rx = Math.min(x1, x2);
      const ry = Math.min(y1, y2);
      const rw = Math.abs(x2 - x1);
      const rh = Math.abs(y2 - y1);
      ctx.fillRect(rx, ry, rw, rh);
      ctx.strokeRect(rx, ry, rw, rh);
      ctx.restore();
    }

    // 7. Top-left HUD status capsule
    this._drawStatusCapsule(ctx, s);

    // 8. Critical overlay (engine or disconnected)
    if (disconnected) {
      this._drawCriticalOverlay(
        ctx,
        cw,
        ch,
        "Bağlantı koptu. Dron sabitlenmiş olmalı; DualSense ile kontrolü doğrulayın."
      );
    } else if (s.critical_overlay) {
      this._drawCriticalOverlay(ctx, cw, ch, s.critical_overlay);
    }
  }

  _drawCornerBrackets(ctx, x, y, w, h, arm) {
    ctx.beginPath();
    ctx.moveTo(x, y + arm); ctx.lineTo(x, y); ctx.lineTo(x + arm, y);
    ctx.moveTo(x + w - arm, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + arm);
    ctx.moveTo(x + w, y + h - arm); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w - arm, y + h);
    ctx.moveTo(x + arm, y + h); ctx.lineTo(x, y + h); ctx.lineTo(x, y + h - arm);
    ctx.stroke();
  }

  _drawRing(ctx, center, radiusPx, cw, ch, fw, fh, color, dashed, withHandle) {
    if (!center) return;
    const p = frameToCanvas(center[0], center[1], cw, ch, fw, fh);
    const r = (radiusPx / fh) * ch;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    if (dashed) ctx.setLineDash([5, 5]);
    ctx.beginPath();
    ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(p.x, p.y, 3, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    if (withHandle) {
      ctx.setLineDash([]);
      ctx.fillStyle = "#F5F5F7";
      ctx.strokeStyle = color;
      ctx.beginPath();
      ctx.arc(p.x + r, p.y, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
    ctx.restore();
  }

  _drawTouchDot(ctx, xy, cw, ch, fw, fh, color) {
    const p = frameToCanvas(xy[0], xy[1], cw, ch, fw, fh);
    ctx.save();
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(p.x, p.y, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  _drawStatusCapsule(ctx, s) {
    let label = `${s.flight_mode} • ${Math.round(s.inference_ms || 0)} ms`;
    let color = "#30D158";
    if (s.rth && s.rth.active) {
      const stepPart =
        s.rth.state === "STEP_SCAN"
          ? ` (${s.rth.scan_step}/${s.rth.total_steps})`
          : "";
      label = `RTH • ${s.rth.state || "ACTIVE"}${stepPart}`;
      color = s.rth.state === "VISUAL_APPROACH" ? "#30D158" : "#0A84FF";
    } else if (s.manual_active || s.flight_mode === "MANUAL") {
      label = "MANUAL";
      color = "#FFD60A";
    } else if (s.yaw_search_active) {
      label = "YAW SEARCH";
      color = "#FF9F0A";
    } else if (s.track_state === "VISUAL_FALLBACK") {
      label = "VISUAL FALLBACK";
      color = "#FF9F0A";
    } else if (s.track_state === "KALMAN_COAST") {
      label = "COAST";
      color = "#FF9F0A";
    } else if (s.track_state === "BLUR_COMP") {
      label = "BLUR COMP";
      color = "#0A84FF";
    } else if (s.tracking_active && s.track_state === "LOCKED") {
      label = `LOCKED • ${Math.round(s.inference_ms || 0)} ms`;
      color = "#0A84FF";
    } else if (!s.tracking_active) {
      label = "STANDBY";
      color = "#A1A1AA";
    }

    ctx.save();
    ctx.font = "700 11px Menlo, Consolas, monospace";
    const tw = ctx.measureText(label).width + 26;
    ctx.fillStyle = "rgba(13, 14, 17, 0.85)";
    ctx.strokeStyle = "rgba(255, 255, 255, 0.14)";
    ctx.beginPath();
    ctx.roundRect(12, 12, tw, 24, 12);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(23, 24, 4, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#F5F5F7";
    ctx.fillText(label, 32, 28);
    ctx.restore();
  }

  _drawWaitingCard(ctx, cw, ch) {
    ctx.save();
    ctx.fillStyle = "rgba(20, 22, 26, 0.9)";
    ctx.strokeStyle = "rgba(255, 255, 255, 0.12)";
    const w = Math.min(340, cw - 32);
    const h = 76;
    const x = (cw - w) * 0.5;
    const y = (ch - h) * 0.5;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 10);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#F5F5F7";
    ctx.font = "600 14px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Görüntü bekleniyor", cw * 0.5, y + 32);
    ctx.fillStyle = "#A1A1AA";
    ctx.font = "12px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.fillText("Telefonu bağlayın veya Demo Video / Görsel seçin.", cw * 0.5, y + 54);
    ctx.restore();
  }

  _drawCriticalOverlay(ctx, cw, ch, text) {
    ctx.save();
    ctx.fillStyle = "rgba(255, 69, 58, 0.28)";
    ctx.fillRect(0, 0, cw, ch);
    ctx.fillStyle = "rgba(20, 22, 26, 0.94)";
    ctx.strokeStyle = "#FF453A";
    ctx.lineWidth = 2;
    const w = Math.min(480, cw - 32);
    const h = 84;
    const x = (cw - w) * 0.5;
    const y = (ch - h) * 0.5;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 10);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#FF453A";
    ctx.font = "700 13px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("KRİTİK GÜVENLİK UYARISI", cw * 0.5, y + 30);
    ctx.fillStyle = "#F5F5F7";
    ctx.font = "12px -apple-system, BlinkMacSystemFont, sans-serif";
    ctx.fillText(String(text).slice(0, 86), cw * 0.5, y + 54);
    ctx.restore();
  }
}
