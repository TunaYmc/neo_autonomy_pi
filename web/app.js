/** Main entry point for Neo Autonomy Web UI (zero build step, ES modules). */

import { InputController } from "./modules/input.js";
import { OverlayRenderer } from "./modules/overlay.js";
import { DiagDrawer } from "./modules/panels/diag_drawer.js";
import { SettingsModal } from "./modules/panels/settings_modal.js";
import { TopBarPanel } from "./modules/panels/top_bar.js";
import { WizardPanel } from "./modules/panels/wizard_panel.js";
import { Store } from "./modules/store.js";
import { VideoView } from "./modules/video.js";
import { WSClient } from "./modules/ws.js";

const store = new Store();
const videoView = new VideoView(
  document.getElementById("videoPane"),
  document.getElementById("videoStage"),
  document.getElementById("liveFeed"),
  document.getElementById("hudCanvas")
);
const overlay = new OverlayRenderer(document.getElementById("hudCanvas"), store);

const ws = new WSClient({
  onState: (snap) => {
    videoView.updateFrameSize(snap.frame_w, snap.frame_h);
    store.setStateSnapshot(snap);
  },
  onEvent: (kind, d) => {
    if (kind === "toast" || kind === "critical" || kind === "alert" || kind === "mode") {
      if (d && (d.title || d.instruction)) {
        const sev = kind === "critical" ? "critical" : (kind === "toast" ? "info" : "warning");
        store.setToast(sev, d.title || "", d.instruction || "");
      }
    }
  },
  onAck: (ack) => {
    if (!ack.ok && ack.reason && ack.reason !== "duplicate_id") {
      if (ack.reason === "read_only") {
        store.setToast("warning", "Salt Okunur Sekme", "Kontrol başka bir aktif sekmede.");
      } else if (ack.reason === "roi_too_small") {
        store.setToast("warning", "ROI Çok Küçük", "Kutu kenarları en az 20 piksel olmalıdır.");
      }
    }
  },
  onStatus: (status, rttMs) => store.setConnStatus(status, rttMs),
  onVersionMismatch: () => store.setVersionMismatch(),
  onServerShutdown: () => {
    const ov = document.getElementById("shutdownOverlay");
    if (ov) ov.hidden = false;
    try { window.close(); } catch (_e) {}
  },
});

const settingsModal = new SettingsModal(store, ws);
const diagDrawer = new DiagDrawer(store);
const topBar = new TopBarPanel(store, ws, {
  onOpenSettings: () => settingsModal.open(),
  onToggleDiag: () => diagDrawer.toggle(),
});
const wizard = new WizardPanel(store, ws);
new InputController(document.getElementById("hudCanvas"), store, ws);

store.subscribe((st) => {
  topBar.render(st);
  wizard.render(st);
});

overlay.start();
ws.connect();
