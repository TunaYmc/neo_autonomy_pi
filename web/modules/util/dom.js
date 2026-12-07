/** DOM diff helpers so only changed nodes are mutated. */

export function setTextIfChanged(el, text) {
  if (!el) return;
  const str = String(text ?? "");
  if (el.textContent !== str) {
    el.textContent = str;
  }
}

export function setClassIfChanged(el, cls) {
  if (!el) return;
  if (el.className !== cls) {
    el.className = cls;
  }
}

export function setAttrIfChanged(el, attr, val) {
  if (!el) return;
  const s = String(val);
  if (el.getAttribute(attr) !== s) {
    el.setAttribute(attr, s);
  }
}

export function setDisabledIfChanged(el, disabled) {
  if (!el) return;
  const b = Boolean(disabled);
  if (el.disabled !== b) {
    el.disabled = b;
  }
}
