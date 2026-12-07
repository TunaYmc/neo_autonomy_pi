/** Qt key name <-> KeyboardEvent.code mapping & validation. */

const QT_TO_CODE = {
  Space: "Space",
  Escape: "Escape",
  Esc: "Escape",
  Return: "Enter",
  Enter: "Enter",
  Tab: "Tab",
  Backspace: "Backspace",
};

for (let i = 0; i < 26; i += 1) {
  const ch = String.fromCharCode(65 + i);
  QT_TO_CODE[ch] = `Key${ch}`;
}
for (let i = 0; i <= 9; i += 1) {
  QT_TO_CODE[String(i)] = `Digit${i}`;
}
for (let i = 1; i <= 12; i += 1) {
  QT_TO_CODE[`F${i}`] = `F${i}`;
}

const CODE_TO_QT = {};
for (const [qt, code] of Object.entries(QT_TO_CODE)) {
  if (!CODE_TO_QT[code]) CODE_TO_QT[code] = qt;
}

export function qtKeyToCode(qtName) {
  const clean = String(qtName || "").trim();
  if (!clean) return null;
  if (QT_TO_CODE[clean]) return QT_TO_CODE[clean];
  const upper = clean.toUpperCase();
  if (QT_TO_CODE[upper]) return QT_TO_CODE[upper];
  const cap = clean.charAt(0).toUpperCase() + clean.slice(1).toLowerCase();
  return QT_TO_CODE[cap] || null;
}

export function eventToQtKeyName(ev) {
  if (!ev) return { ok: false, key: "", reason: "Geçersiz tuş olayı." };
  if (ev.ctrlKey || ev.altKey || ev.metaKey || ev.shiftKey) {
    return {
      ok: false,
      key: "",
      reason: "Değiştirici tuşlu (Ctrl/Alt/Shift/Meta) bileşimler desteklenmiyor; tek tuş seçin.",
    };
  }
  const qt = CODE_TO_QT[ev.code];
  if (!qt) {
    return {
      ok: false,
      key: "",
      reason: `Desteklenmeyen tuş: ${ev.code || ev.key}`,
    };
  }
  return { ok: true, key: qt, reason: "" };
}
