/** Hidden-by-default diagnostics drawer polling /api/diag. */

import { setTextIfChanged } from "../util/dom.js";

export class DiagDrawer {
  constructor(store) {
    this._store = store;
    this._drawer = document.getElementById("diagDrawer");
    this._pre = document.getElementById("diagJson");
    this._procCpu = document.getElementById("diagProcCpu");
    this._procRam = document.getElementById("diagProcRam");
    this._sysRam = document.getElementById("diagSysRam");
    this._btnClose = document.getElementById("btnDiagClose");
    this._timer = null;

    this._btnClose.addEventListener("click", () => this.toggle(false));
  }

  toggle(forceOpen = null) {
    const next = forceOpen === null ? this._drawer.hidden : Boolean(forceOpen);
    this._drawer.hidden = !next;
    this._store.setDiagOpen(next);
    clearInterval(this._timer);
    if (next) {
      this._poll();
      this._timer = setInterval(() => this._poll(), 1000);
    }
  }

  async _poll() {
    try {
      const res = await fetch("/api/diag");
      if (!res.ok) return;
      const d = await res.json();
      const sys = d.system || {};
      if (this._procCpu) setTextIfChanged(this._procCpu, `${Number(sys.proc_cpu_pct || 0).toFixed(1)}%`);
      if (this._procRam) setTextIfChanged(this._procRam, `${Number(sys.proc_ram_mb || 0).toFixed(1)} MB`);
      if (this._sysRam) setTextIfChanged(this._sysRam, `${Number(sys.sys_ram_pct || 0).toFixed(1)}%`);
      setTextIfChanged(this._pre, JSON.stringify(d, null, 2));
    } catch (_e) {}
  }
}
