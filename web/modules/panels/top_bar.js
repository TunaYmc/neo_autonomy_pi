/** Top bar: Demo upload/stop, Settings, Diagnostics, Shutdown, link badge, FPS/ms/age/RTT. */

import { setClassIfChanged, setTextIfChanged } from "../util/dom.js";

export class TopBarPanel {
  constructor(store, ws, { onOpenSettings, onToggleDiag }) {
    this._store = store;
    this._ws = ws;

    this._demoBtn = document.getElementById("btnDemo");
    this._demoInput = document.getElementById("demoFileInput");
    this._settingsBtn = document.getElementById("btnSettings");
    this._diagBtn = document.getElementById("btnDiag");
    this._shutdownBtn = document.getElementById("btnShutdown");
    this._connBadge = document.getElementById("connBadge");
    this._fpsVal = document.getElementById("topFps");
    this._infVal = document.getElementById("topInfMs");
    this._ageVal = document.getElementById("topFrameAge");
    this._rttVal = document.getElementById("topRtt");
    this._staleBadge = document.getElementById("staleBadge");
    this._verBanner = document.getElementById("versionBanner");

    this._demoBtn.addEventListener("click", () => {
      this._demoBtn.blur();
      const s = this._store.state;
      if (s && s.demo_mode) {
        this._ws.sendCommand("demo_stop", {});
      } else {
        this._demoInput.value = "";
        this._demoInput.click();
      }
    });

    this._demoInput.addEventListener("change", async () => {
      const file = this._demoInput.files && this._demoInput.files[0];
      if (!file) return;
      try {
        const res = await fetch(`/api/demo/upload?filename=${encodeURIComponent(file.name)}`, {
          method: "POST",
          body: file,
        });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          this._store.setToast("warning", "Demo Yüklenemedi", data.detail || "Geçersiz dosya.");
          return;
        }
        this._ws.sendCommand("demo_start", { filename: data.filename });
      } catch (_e) {
        this._store.setToast("warning", "Demo Yüklenemedi", "Sunucuya dosya gönderilemedi.");
      }
    });

    this._settingsBtn.addEventListener("click", () => {
      this._settingsBtn.blur();
      onOpenSettings();
    });

    this._diagBtn.addEventListener("click", () => {
      this._diagBtn.blur();
      onToggleDiag();
    });

    this._shutdownBtn.addEventListener("click", async () => {
      this._shutdownBtn.blur();
      if (!confirm("Yer istasyonu ve uçuş kayıtları güvenle kapatılacak. Devam edilsin mi?")) return;
      try {
        await fetch("/api/shutdown", { method: "POST" });
        this._store.setToast("warning", "Kapatılıyor", "Güvenli kapatma başlatıldı.");
      } catch (_e) {}
    });
  }

  render(store) {
    const s = store.state;
    if (store.versionMismatch) {
      this._verBanner.hidden = false;
    }

    const st = store.connStatus;
    if (st === "connected") {
      setTextIfChanged(this._connBadge, "Bağlı");
      setClassIfChanged(this._connBadge, "badge badge-ok");
    } else if (st === "reconnecting") {
      setTextIfChanged(this._connBadge, "Yeniden bağlanıyor");
      setClassIfChanged(this._connBadge, "badge badge-warn");
    } else {
      setTextIfChanged(this._connBadge, "Bağlantı koptu");
      setClassIfChanged(this._connBadge, "badge badge-crit");
    }

    setTextIfChanged(this._rttVal, `${Math.round(store.rttMs)} ms`);

    if (!s) return;
    const demoLbl = this._demoBtn.querySelector("span") || this._demoBtn;
    setTextIfChanged(demoLbl, s.demo_mode ? "Canlı Moda Dön" : "Demo Video / Görsel");
    setTextIfChanged(this._fpsVal, `${(s.fps || 0).toFixed(1)} FPS`);
    setTextIfChanged(this._infVal, `${Math.round(s.inference_ms || 0)} ms`);
    const age = Math.round(s.frame_age_ms || 0);
    setTextIfChanged(this._ageVal, `${age} ms`);
    this._staleBadge.hidden = !(s.frame_w > 0 && age > 500);
  }
}
