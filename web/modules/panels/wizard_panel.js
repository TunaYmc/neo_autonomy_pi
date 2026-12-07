/** Right control panel: status dots, alert, stepper, mode/profile/orbit/sliders, joystick calibration, estop. */

import { setClassIfChanged, setDisabledIfChanged, setTextIfChanged } from "../util/dom.js";
import { formatDistanceLabel, formatSigned } from "../util/format.js";
import { isRingOutOfBounds } from "../util/geom.js";

export class WizardPanel {
  constructor(store, ws) {
    this._store = store;
    this._ws = ws;
    this._lastAlertKey = "";
    this._debounceTimers = new Map();
    this._sliderDragging = { orbit: false, dist: false, speed: false };
    this._sliderLockUntil = { orbit: 0, dist: 0, speed: 0 };
    this._sliderLastSent = { orbit: 0, dist: 0, speed: 0 };

    // Status dots & alert
    this._dotPhone = document.getElementById("dotPhone");
    this._dotDs = document.getElementById("dotDs");
    this._dotLand = document.getElementById("dotLand");
    this._dotGpu = document.getElementById("dotGpu");
    this._dotDual = document.getElementById("dotDual");
    this._lblGpu = document.getElementById("lblGpu");
    this._lblDual = document.getElementById("lblDual");
    this._alertBox = document.getElementById("alertBox");
    this._alertTitle = document.getElementById("alertTitle");
    this._alertMsg = document.getElementById("alertMsg");
    this._dsTelemetry = document.getElementById("dsTelemetry");
    this._estopLatchNote = document.getElementById("estopLatchNote");

    // Stepper & main actions
    this._pills = [1, 2, 3, 4].map((n) => document.getElementById(`stepPill${n}`));
    this._stepText = document.getElementById("stepText");
    this._btnRecalib = document.getElementById("btnRecalib");
    this._btnTrack = document.getElementById("btnTrack");
    this._btnBookmark = document.getElementById("btnBookmark");
    this._btnEstop = document.getElementById("btnEstop");

    // Mode, orbit, profile, sliders
    this._modeBtns = Array.from(document.querySelectorAll("[data-mode]"));
    this._orbitBox = document.getElementById("orbitBox");
    this._btnOrbitLeft = document.getElementById("btnOrbitLeft");
    this._btnOrbitRight = document.getElementById("btnOrbitRight");
    this._rngOrbitSpeed = document.getElementById("rngOrbitSpeed");
    this._lblOrbitSpeed = document.getElementById("lblOrbitSpeed");
    this._profileBtns = Array.from(document.querySelectorAll("[data-profile]"));
    this._profileDesc = document.getElementById("profileDesc");
    this._rngDist = document.getElementById("rngDist");
    this._lblDist = document.getElementById("lblDist");
    this._rngSpeed = document.getElementById("rngSpeed");
    this._lblSpeed = document.getElementById("lblSpeed");
    this._speedClampNote = document.getElementById("speedClampNote");

    // Calibration
    this._btnAutoCal = document.getElementById("btnAutoCal");
    this._autoCalNote = document.getElementById("autoCalNote");
    this._btnCalLeft = document.getElementById("btnCalLeft");
    this._btnCalRight = document.getElementById("btnCalRight");
    this._leftCalHint = document.getElementById("leftCalHint");
    this._numRadLeft = document.getElementById("numRadLeft");
    this._numRadRight = document.getElementById("numRadRight");
    this._btnLeftMinus = document.getElementById("btnLeftMinus");
    this._btnLeftPlus = document.getElementById("btnLeftPlus");
    this._btnRightMinus = document.getElementById("btnRightMinus");
    this._btnRightPlus = document.getElementById("btnRightPlus");
    this._leftRingWarn = document.getElementById("leftRingWarn");
    this._rightRingWarn = document.getElementById("rightRingWarn");
    this._radClampNote = document.getElementById("radClampNote");

    // Hibrit RTH & Pilot Profili
    this._btnRthToggle = document.getElementById("btnRthToggle");
    this._btnPilotCapture = document.getElementById("btnPilotCapture");
    this._btnPilotSave = document.getElementById("btnPilotSave");
    this._btnPilotReset = document.getElementById("btnPilotReset");
    this._pilotLockBadge = document.getElementById("pilotLockBadge");
    this._pilotColorsRow = document.getElementById("pilotColorsRow");
    this._rthLiveStatus = document.getElementById("rthLiveStatus");
    this._btnRthStart = document.getElementById("btnRthStart");
    this._lastPilotColorsKey = "";

    this._wire();
  }

  _throttled(key, intervalMs, fn) {
    const now = performance.now();
    const elapsed = now - (this._sliderLastSent[key] || 0);
    clearTimeout(this._debounceTimers.get(key));
    if (elapsed >= intervalMs) {
      this._sliderLastSent[key] = now;
      fn();
    } else {
      this._debounceTimers.set(
        key,
        setTimeout(() => {
          this._sliderLastSent[key] = performance.now();
          fn();
        }, intervalMs - elapsed)
      );
    }
  }

  _bindSlider(key, el, labelEl, formatFn, sendFn) {
    const lock = (ms) => {
      this._sliderLockUntil[key] = performance.now() + ms;
    };
    const startDrag = () => {
      this._sliderDragging[key] = true;
      lock(800);
    };
    const endDrag = () => {
      this._sliderDragging[key] = false;
      lock(400);
      clearTimeout(this._debounceTimers.get(key));
      setTextIfChanged(labelEl, formatFn(el.value));
      sendFn();
    };
    el.addEventListener("pointerdown", startDrag);
    el.addEventListener("mousedown", startDrag);
    el.addEventListener("touchstart", startDrag, { passive: true });
    el.addEventListener("input", () => {
      lock(800);
      setTextIfChanged(labelEl, formatFn(el.value));
      this._throttled(key, 60, sendFn);
    });
    el.addEventListener("pointerup", endDrag);
    el.addEventListener("mouseup", endDrag);
    el.addEventListener("touchend", endDrag);
    el.addEventListener("change", () => {
      el.blur();
      endDrag();
    });
  }

  _wire() {
    this._btnRecalib.addEventListener("click", () => {
      this._btnRecalib.blur();
      this._ws.sendCommand("recalibrate", {});
    });
    this._btnTrack.addEventListener("click", () => {
      this._btnTrack.blur();
      this._ws.sendCommand("toggle_tracking", {});
    });
    this._btnBookmark.addEventListener("click", () => {
      this._btnBookmark.blur();
      this._ws.sendCommand("blackbox_bookmark", {});
    });
    this._btnEstop.addEventListener("click", () => {
      this._btnEstop.blur();
      this._ws.sendCommand("emergency_stop", {});
    });

    for (const btn of this._modeBtns) {
      btn.addEventListener("click", () => {
        btn.blur();
        this._ws.sendCommand("set_flight_mode", { mode: btn.dataset.mode });
      });
    }
    for (const btn of this._profileBtns) {
      btn.addEventListener("click", () => {
        btn.blur();
        this._sliderLockUntil.speed = 0;
        this._ws.sendCommand("set_flight_profile", { profile: btn.dataset.profile });
      });
    }

    this._btnOrbitLeft.addEventListener("click", () => {
      this._btnOrbitLeft.blur();
      const sp = parseFloat(this._rngOrbitSpeed.value) || 0.25;
      this._ws.sendCommand("set_orbit_params", { direction: -1, speed_pct: sp });
    });
    this._btnOrbitRight.addEventListener("click", () => {
      this._btnOrbitRight.blur();
      const sp = parseFloat(this._rngOrbitSpeed.value) || 0.25;
      this._ws.sendCommand("set_orbit_params", { direction: 1, speed_pct: sp });
    });
    const sendOrbitSpeed = () => {
      const s = this._store.state;
      const dir = s && s.orbit ? s.orbit.direction : 1;
      const sp = parseFloat(this._rngOrbitSpeed.value) || 0.25;
      setTextIfChanged(this._lblOrbitSpeed, `%${Math.round(sp * 100)}`);
      this._ws.sendCommand("set_orbit_params", { direction: dir, speed_pct: sp });
    };
    this._bindSlider(
      "orbit",
      this._rngOrbitSpeed,
      this._lblOrbitSpeed,
      (v) => `%${Math.round((parseFloat(v) || 0.25) * 100)}`,
      sendOrbitSpeed
    );

    const sendDist = () => {
      const v = parseInt(this._rngDist.value, 10) || 0;
      setTextIfChanged(this._lblDist, formatDistanceLabel(v));
      this._ws.sendCommand("set_follow_distance", { offset: v });
    };
    this._bindSlider(
      "dist",
      this._rngDist,
      this._lblDist,
      (v) => formatDistanceLabel(parseInt(v, 10) || 0),
      sendDist
    );

    const sendSpeed = () => {
      const pct = parseInt(this._rngSpeed.value, 10) || 50;
      setTextIfChanged(this._lblSpeed, `%${pct}`);
      this._ws.sendCommand("set_max_speed", { pct }, (ack) => {
        if (ack && ack.d && ack.d.clamped) {
          this._rngSpeed.value = String(ack.d.pct);
          setTextIfChanged(this._lblSpeed, `%${ack.d.pct}`);
          this._speedClampNote.hidden = false;
          setTimeout(() => { this._speedClampNote.hidden = true; }, 2500);
        }
      });
    };
    this._bindSlider(
      "speed",
      this._rngSpeed,
      this._lblSpeed,
      (v) => `%${parseInt(v, 10) || 50}`,
      sendSpeed
    );

    this._btnAutoCal.addEventListener("click", async () => {
      this._btnAutoCal.blur();
      this._btnAutoCal.disabled = true;
      try {
        const res = await fetch("/api/calibrate/auto", { method: "POST" });
        const data = await res.json();
        const msg = data.message || (data.ok ? "Otomatik kalibrasyon tamamlandı." : "Algılanamadı.");
        setTextIfChanged(this._autoCalNote, msg);
        setClassIfChanged(this._autoCalNote, data.ok ? "muted-line" : "warn-line");
        this._autoCalNote.hidden = false;
        if (this._store && typeof this._store.setToast === "function") {
          this._store.setToast({
            severity: data.ok ? "ok" : "warning",
            title: data.ok ? "Otomatik Kalibrasyon" : "Algılanamadı",
            instruction: msg,
          });
        }
        setTimeout(() => { this._autoCalNote.hidden = true; }, 4500);
      } catch (_e) {
        setTextIfChanged(this._autoCalNote, "Otomatik kalibrasyon isteği başarısız oldu.");
        setClassIfChanged(this._autoCalNote, "warn-line");
        this._autoCalNote.hidden = false;
      } finally {
        this._btnAutoCal.disabled = false;
      }
    });

    this._btnCalLeft.addEventListener("click", () => {
      this._btnCalLeft.blur();
      const cur = this._store.state && this._store.state.calibrating_side;
      this._ws.sendCommand("calibrate_side", { side: cur === "LEFT" ? "" : "LEFT" });
    });
    this._btnCalRight.addEventListener("click", () => {
      this._btnCalRight.blur();
      const cur = this._store.state && this._store.state.calibrating_side;
      this._ws.sendCommand("calibrate_side", { side: cur === "RIGHT" ? "" : "RIGHT" });
    });

    const sendRadius = (side, val) => {
      this._ws.sendCommand("set_joystick_radius", { side, radius_px: val }, (ack) => {
        if (ack && ack.d && ack.d.clamped) {
          setTextIfChanged(this._radClampNote, `Yarıçap sınıra (${ack.d.radius_px} px) sıkıştırıldı.`);
          this._radClampNote.hidden = false;
          setTimeout(() => { this._radClampNote.hidden = true; }, 2500);
        }
      });
    };
    this._numRadLeft.addEventListener("change", () => {
      this._numRadLeft.blur();
      sendRadius("LEFT", parseInt(this._numRadLeft.value, 10) || 85);
    });
    this._numRadRight.addEventListener("change", () => {
      this._numRadRight.blur();
      sendRadius("RIGHT", parseInt(this._numRadRight.value, 10) || 85);
    });
    this._btnLeftMinus.addEventListener("click", () => {
      this._btnLeftMinus.blur();
      const cur = (this._store.state && this._store.state.joystick.left.radius_px) || 85;
      sendRadius("LEFT", cur - 4);
    });
    this._btnLeftPlus.addEventListener("click", () => {
      this._btnLeftPlus.blur();
      const cur = (this._store.state && this._store.state.joystick.left.radius_px) || 85;
      sendRadius("LEFT", cur + 4);
    });
    this._btnRightMinus.addEventListener("click", () => {
      this._btnRightMinus.blur();
      const cur = (this._store.state && this._store.state.joystick.right.radius_px) || 85;
      sendRadius("RIGHT", cur - 4);
    });
    this._btnRightPlus.addEventListener("click", () => {
      this._btnRightPlus.blur();
      const cur = (this._store.state && this._store.state.joystick.right.radius_px) || 85;
      sendRadius("RIGHT", cur + 4);
    });

    // Hibrit RTH & Pilot Profili
    this._btnRthToggle.addEventListener("click", () => {
      this._btnRthToggle.blur();
      const cur = Boolean(this._store.state && this._store.state.rth && this._store.state.rth.enabled);
      this._ws.sendCommand("set_rth_enabled", { enabled: !cur });
    });
    this._btnPilotCapture.addEventListener("click", () => {
      this._btnPilotCapture.blur();
      const cur = Boolean(this._store.state && this._store.state.rth && this._store.state.rth.pilot_capture_mode);
      this._ws.sendCommand("set_pilot_capture_mode", { active: !cur });
    });
    this._btnPilotSave.addEventListener("click", () => {
      this._btnPilotSave.blur();
      this._ws.sendCommand("pilot_save", {});
    });
    this._btnPilotReset.addEventListener("click", () => {
      this._btnPilotReset.blur();
      this._ws.sendCommand("pilot_reset", {});
    });
    this._btnRthStart.addEventListener("click", () => {
      this._btnRthStart.blur();
      this._ws.sendCommand("toggle_rth", {});
    });
  }

  render(store) {
    const s = store.state;
    if (!s) return;

    // Status dots
    setClassIfChanged(this._dotPhone, `dot ${s.status.phone_ok || s.demo_mode ? "dot-ok" : "dot-err"}`);
    setClassIfChanged(this._dotDs, `dot ${s.status.ds_ok ? "dot-ok" : "dot-muted"}`);
    setClassIfChanged(this._dotLand, `dot ${s.status.landscape_ok ? "dot-ok" : "dot-warn"}`);
    setClassIfChanged(this._dotGpu, `dot ${s.models_ready ? "dot-ok" : "dot-warn"}`);
    setTextIfChanged(this._lblGpu, s.status.compute_device || "CPU");
    const dualAllowed = s.demo_mode || s.status.dual_touch;
    setClassIfChanged(this._dotDual, `dot ${dualAllowed ? "dot-ok" : "dot-muted"}`);
    setTextIfChanged(this._lblDual, dualAllowed ? "Çift Joy." : "Tek Joy.");

    // Single-line alert (only update/animate if changed)
    const activeAlert = store.toast && (Date.now() - store.toast.ts) < 3500 ? store.toast : s.alert;
    const alertKey = `${activeAlert.severity}|${activeAlert.title}|${activeAlert.instruction}`;
    if (alertKey !== this._lastAlertKey) {
      this._lastAlertKey = alertKey;
      setClassIfChanged(this._alertBox, `alert-box alert-${activeAlert.severity || "info"}`);
      setTextIfChanged(this._alertTitle, activeAlert.title || "");
      setTextIfChanged(this._alertMsg, activeAlert.instruction || "");
    }

    // DualSense telemetry
    const ds = s.dualsense;
    setTextIfChanged(
      this._dsTelemetry,
      `DS4/DS5: L(${formatSigned(ds.lx)}, ${formatSigned(ds.ly)}) R(${formatSigned(ds.rx)}, ${formatSigned(ds.ry)})`
    );

    // Stepper
    this._pills.forEach((pill, idx) => {
      const n = idx + 1;
      let cls = "step-pill";
      if (n < s.step) cls += " step-done";
      else if (n === s.step) cls += " step-active";
      setClassIfChanged(pill, cls);
    });
    setTextIfChanged(this._stepText, s.step_text);

    setDisabledIfChanged(this._btnRecalib, s.step < 2);
    const canTrack = s.step === 4 && s.flight_mode !== "MANUAL" && s.models_ready;
    setDisabledIfChanged(this._btnTrack, !canTrack && !s.tracking_active);
    setTextIfChanged(this._btnTrack, s.tracking_active ? "Takibi Durdur" : "Takibi Başlat");
    setClassIfChanged(this._btnTrack, s.tracking_active ? "btn btn-tracking" : "btn btn-primary");

    setDisabledIfChanged(this._btnBookmark, !s.blackbox.active);

    // Estop label + latch
    const escKey = (s.keys && s.keys.emergency_stop) || "Escape";
    setTextIfChanged(this._btnEstop, `Acil Durdur / Hover (${escKey})`);
    this._estopLatchNote.hidden = !s.estop_latched;

    // Modes & Circle orbit
    for (const btn of this._modeBtns) {
      const active = btn.dataset.mode === s.flight_mode;
      setClassIfChanged(btn, active ? "seg-btn seg-active" : "seg-btn");
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    }
    this._orbitBox.hidden = s.flight_mode !== "CIRCLE";
    const dirLeft = s.orbit.direction === -1;
    setClassIfChanged(this._btnOrbitLeft, dirLeft ? "seg-btn seg-active" : "seg-btn");
    this._btnOrbitLeft.setAttribute("aria-pressed", dirLeft ? "true" : "false");
    setClassIfChanged(this._btnOrbitRight, !dirLeft ? "seg-btn seg-active" : "seg-btn");
    this._btnOrbitRight.setAttribute("aria-pressed", !dirLeft ? "true" : "false");
    const nowMs = performance.now();
    if (!this._sliderDragging.orbit && nowMs >= this._sliderLockUntil.orbit && document.activeElement !== this._rngOrbitSpeed) {
      this._rngOrbitSpeed.value = String(s.orbit.speed_pct);
      setTextIfChanged(this._lblOrbitSpeed, `%${Math.round(s.orbit.speed_pct * 100)}`);
    }

    // Profile & sliders
    for (const btn of this._profileBtns) {
      const active = btn.dataset.profile === s.flight_profile;
      setClassIfChanged(btn, active ? "seg-btn seg-active" : "seg-btn");
    }
    setTextIfChanged(this._profileDesc, s.flight_profile_desc);
    if (!this._sliderDragging.dist && nowMs >= this._sliderLockUntil.dist && document.activeElement !== this._rngDist) {
      this._rngDist.value = String(s.follow_distance);
      setTextIfChanged(this._lblDist, formatDistanceLabel(s.follow_distance));
    }
    if (!this._sliderDragging.speed && nowMs >= this._sliderLockUntil.speed && document.activeElement !== this._rngSpeed) {
      this._rngSpeed.value = String(s.max_speed);
      setTextIfChanged(this._lblSpeed, `%${s.max_speed}`);
    }

    // Joystick calibration
    const rthActiveForCal = Boolean(s.rth && s.rth.active);
    setDisabledIfChanged(this._btnAutoCal, Boolean(s.tracking_active || rthActiveForCal));
    const leftEnabled = Boolean(s.joystick.left.enabled);
    setDisabledIfChanged(this._btnCalLeft, !leftEnabled);
    setDisabledIfChanged(this._numRadLeft, !leftEnabled);
    setDisabledIfChanged(this._btnLeftMinus, !leftEnabled);
    setDisabledIfChanged(this._btnLeftPlus, !leftEnabled);
    this._leftCalHint.hidden = leftEnabled;

    setClassIfChanged(
      this._btnCalLeft,
      s.calibrating_side === "LEFT" ? "btn btn-accent" : "btn"
    );
    setClassIfChanged(
      this._btnCalRight,
      s.calibrating_side === "RIGHT" ? "btn btn-accent" : "btn"
    );

    if (document.activeElement !== this._numRadLeft) {
      this._numRadLeft.value = String(s.joystick.left.radius_px);
    }
    if (document.activeElement !== this._numRadRight) {
      this._numRadRight.value = String(s.joystick.right.radius_px);
    }

    this._leftRingWarn.hidden = !(
      leftEnabled &&
      isRingOutOfBounds(s.joystick.left.center, s.joystick.left.radius_px, s.frame_w, s.frame_h)
    );
    this._rightRingWarn.hidden = !isRingOutOfBounds(
      s.joystick.right.center,
      s.joystick.right.radius_px,
      s.frame_w,
      s.frame_h
    );

    // Hibrit RTH & Pilot Profili
    const rth = s.rth || {};
    const rthEnabled = Boolean(rth.enabled);
    const rthActive = Boolean(rth.active);
    const rthReady = Boolean(rth.ready);
    const pilotCap = Boolean(rth.pilot_capture_mode);
    const pilotLocked = Boolean(rth.pilot_locked);
    const rthKey = (s.keys && s.keys.rth_toggle) || "R";

    setTextIfChanged(
      this._btnRthToggle,
      `Hibrit RTH Aktif: ${rthEnabled ? "AÇIK" : "KAPALI"}`
    );
    setClassIfChanged(this._btnRthToggle, rthEnabled ? "btn btn-ok" : "btn");
    setClassIfChanged(this._btnPilotCapture, pilotCap ? "btn btn-accent" : "btn");
    setDisabledIfChanged(this._btnPilotReset, !pilotLocked);
    this._pilotLockBadge.hidden = !pilotLocked;
    if (pilotLocked) {
      setClassIfChanged(this._pilotLockBadge, "badge badge-ok");
    }

    const colors = Array.isArray(rth.pilot_colors) ? rth.pilot_colors : [];
    const colorsKey = `${pilotLocked}|${JSON.stringify(colors)}`;
    if (colorsKey !== this._lastPilotColorsKey) {
      this._lastPilotColorsKey = colorsKey;
      this._pilotColorsRow.innerHTML = "";
      if (!pilotLocked || colors.length === 0) {
        this._pilotColorsRow.textContent = pilotLocked
          ? "Pilot profili kaydedildi"
          : "Pilot profili kaydedilmedi";
      } else {
        const swatchHex = {
          Kırmızı: "#FF453A",
          Turuncu: "#FF9F0A",
          Sarı: "#FFD60A",
          Yeşil: "#30D158",
          Mavi: "#0A84FF",
          Mor: "#BF5AF2",
          Siyah: "#3A3A3C",
          Beyaz: "#F5F5F7",
          Gri: "#8E8E93",
        };
        for (const [name, pct] of colors) {
          const pill = document.createElement("span");
          pill.className = "pilot-swatch";
          const dot = document.createElement("span");
          dot.className = "pilot-swatch-dot";
          dot.style.background = swatchHex[name] || "#0A84FF";
          const txt = document.createElement("span");
          txt.textContent = `${name} %${Math.round(pct)}`;
          pill.appendChild(dot);
          pill.appendChild(txt);
          this._pilotColorsRow.appendChild(pill);
        }
      }
    }

    if (rthActive) {
      const corrText = rth.matched_corr > 0 ? ` • Eşleşme %${Math.round(rth.matched_corr * 100)}` : "";
      const stepText = rth.state === "STEP_SCAN" ? ` (${rth.scan_step}/${rth.total_steps})` : "";
      setTextIfChanged(this._rthLiveStatus, `Durum: ${rth.state || "ACTIVE"}${stepText}${corrText}`);
      this._rthLiveStatus.hidden = false;
    } else if (rth.stop_reason) {
      setTextIfChanged(this._rthLiveStatus, `Son RTH: ${rth.stop_reason}`);
      this._rthLiveStatus.hidden = false;
    } else {
      this._rthLiveStatus.hidden = true;
    }

    setDisabledIfChanged(this._btnRthStart, !rthActive && !rthReady);
    setTextIfChanged(
      this._btnRthStart,
      rthActive ? `RTH İptal Et (${rthKey})` : `RTH Başlat (${rthKey})`
    );
    setClassIfChanged(
      this._btnRthStart,
      rthActive ? "btn btn-rth-active" : rthReady ? "btn btn-rth-ready" : "btn btn-rth"
    );
  }
}
