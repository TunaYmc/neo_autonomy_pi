/** Auto-generated settings modal from /api/settings/schema. */

import { eventToQtKeyName } from "../util/keymap.js";

export class SettingsModal {
  constructor(store, ws) {
    this._store = store;
    this._ws = ws;
    this._modal = document.getElementById("settingsModal");
    this._tabsEl = document.getElementById("settingsTabs");
    this._bodyEl = document.getElementById("settingsBody");
    this._errEl = document.getElementById("settingsErrors");
    this._btnApply = document.getElementById("btnSettingsApply");
    this._btnReset = document.getElementById("btnSettingsReset");
    this._btnClose = document.getElementById("btnSettingsClose");

    this._schema = [];
    this._draft = {};
    this._activeTab = "Uçuş & Kontrol";
    this._activeKeyCapture = null;

    this._btnClose.addEventListener("click", () => this.close());
    this._btnReset.addEventListener("click", () => {
      this._ws.sendCommand("reset_settings_defaults", {}, async (ack) => {
        if (ack && ack.ok) await this._loadSchema();
      });
    });
    this._btnApply.addEventListener("click", () => {
      this._errEl.hidden = true;
      this._ws.sendCommand("apply_settings", { values: this._draft }, (ack) => {
        if (ack && ack.ok) {
          this.close();
          return;
        }
        const errs = (ack && ack.d && ack.d.errors) || {};
        const msg = Object.entries(errs)
          .map(([k, v]) => `${k}: ${v}`)
          .join(" | ");
        this._errEl.textContent = msg || (ack && ack.reason) || "Doğrulama hatası.";
        this._errEl.hidden = false;
      });
    });
  }

  async open() {
    this._errEl.hidden = true;
    await this._loadSchema();
    this._modal.hidden = false;
    this._store.setSettingsOpen(true);
  }

  close() {
    if (this._activeKeyCapture) {
      window.removeEventListener("keydown", this._activeKeyCapture, true);
      this._activeKeyCapture = null;
    }
    document.body.dataset.capturingKey = "0";
    this._modal.hidden = true;
    this._store.setSettingsOpen(false);
  }

  async _loadSchema() {
    try {
      const res = await fetch("/api/settings/schema");
      if (!res.ok) return;
      const data = await res.json();
      this._schema = data.schema || [];
      this._draft = { ...(data.values || {}) };
      this._renderTabs();
      this._renderFields();
    } catch (_e) {}
  }

  _renderTabs() {
    const tabs = [...new Set(this._schema.map((s) => s.tab))];
    if (!tabs.includes(this._activeTab) && tabs.length) {
      this._activeTab = tabs[0];
    }
    this._tabsEl.innerHTML = "";
    for (const tab of tabs) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = tab === this._activeTab ? "seg-btn seg-active" : "seg-btn";
      btn.textContent = tab;
      btn.onclick = () => {
        this._activeTab = tab;
        this._renderTabs();
        this._renderFields();
      };
      this._tabsEl.appendChild(btn);
    }
  }

  _renderFields() {
    this._bodyEl.innerHTML = "";
    const items = this._schema.filter((s) => s.tab === this._activeTab);
    for (const item of items) {
      const row = document.createElement("div");
      row.className = "setting-row";

      const info = document.createElement("div");
      info.className = "setting-info";
      const title = document.createElement("div");
      title.className = "setting-title";
      title.textContent = item.title;
      const desc = document.createElement("div");
      desc.className = "setting-desc";
      desc.textContent = item.desc || "";
      info.append(title, desc);

      const ctrlWrap = document.createElement("div");
      ctrlWrap.className = "setting-ctrl";
      const val = this._draft[item.key];

      if (item.type === "bool") {
        const chk = document.createElement("input");
        chk.type = "checkbox";
        chk.checked = Boolean(val);
        chk.onchange = () => { this._draft[item.key] = chk.checked; };
        ctrlWrap.appendChild(chk);
      } else if (item.type === "int" || item.type === "double") {
        const inp = document.createElement("input");
        inp.type = "number";
        if (item.min !== undefined) inp.min = String(item.min);
        if (item.max !== undefined) inp.max = String(item.max);
        if (item.step !== undefined) inp.step = String(item.step);
        inp.value = val !== undefined ? String(val) : "";
        inp.onchange = () => {
          this._draft[item.key] =
            item.type === "int" ? parseInt(inp.value, 10) : parseFloat(inp.value);
        };
        ctrlWrap.appendChild(inp);
      } else if (item.type === "combo") {
        const sel = document.createElement("select");
        for (const opt of item.options || []) {
          const o = document.createElement("option");
          o.value = String(opt.value);
          o.textContent = opt.label;
          if (opt.value === val) o.selected = true;
          sel.appendChild(o);
        }
        sel.onchange = () => { this._draft[item.key] = Number(sel.value); };
        ctrlWrap.appendChild(sel);
      } else if (item.type === "key") {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn key-capture-btn";
        btn.textContent = String(val || "Space");
        btn.onclick = () => {
          if (this._activeKeyCapture) {
            window.removeEventListener("keydown", this._activeKeyCapture, true);
            this._activeKeyCapture = null;
          }
          btn.textContent = "Tuşa basın...";
          document.body.dataset.capturingKey = "1";
          const onKey = (ev) => {
            ev.preventDefault();
            ev.stopPropagation();
            window.removeEventListener("keydown", onKey, true);
            if (this._activeKeyCapture === onKey) this._activeKeyCapture = null;
            document.body.dataset.capturingKey = "0";
            if (ev.code === "Escape") {
              btn.textContent = String(this._draft[item.key] || "");
              return;
            }
            const mapped = eventToQtKeyName(ev);
            if (!mapped.ok) {
              btn.textContent = String(this._draft[item.key] || "");
              this._errEl.textContent = mapped.reason;
              this._errEl.hidden = false;
              return;
            }
            if (item.key === "key_emergency_stop" && !mapped.key) {
              return;
            }
            this._errEl.hidden = true;
            this._draft[item.key] = mapped.key;
            btn.textContent = mapped.key;
          };
          this._activeKeyCapture = onKey;
          window.addEventListener("keydown", onKey, true);
        };
        ctrlWrap.appendChild(btn);
      }

      row.append(info, ctrlWrap);
      this._bodyEl.appendChild(row);
    }
  }
}
