/** Browser self-tests for geom.js, keymap.js, and capture-phase keyboard handler. */

import { createKeyHandler } from "./modules/input.js";
import { clampRadius, clientToFrame, frameToCanvas, isRingOutOfBounds } from "./modules/util/geom.js";
import { eventToQtKeyName, qtKeyToCode } from "./modules/util/keymap.js";

const results = [];

function test(name, fn) {
  try {
    fn();
    results.push({ name, ok: true, msg: "OK" });
  } catch (err) {
    results.push({ name, ok: false, msg: err && err.message ? err.message : String(err) });
  }
}

function assert(cond, msg) {
  if (!cond) throw new Error(msg || "Assertion failed");
}

function approx(a, b, eps = 0.01) {
  assert(Math.abs(a - b) <= eps, `Expected ${a} ≈ ${b}`);
}

test("geom.clientToFrame maps CSS pixels to real frame_w x frame_h", () => {
  const rect = { left: 100, top: 50, width: 640, height: 360 };
  const pt = clientToFrame(420, 230, rect, 1280, 720);
  approx(pt.fx, 640);
  approx(pt.fy, 360);
});

test("geom.frameToCanvas round-trips accurately after resize", () => {
  const c = frameToCanvas(960, 540, 800, 450, 1920, 1080);
  approx(c.x, 400);
  approx(c.y, 225);
});

test("geom.clampRadius and isRingOutOfBounds", () => {
  assert(clampRadius(9, 10, 500) === 10, "min clamp");
  assert(clampRadius(600, 10, 500) === 500, "max clamp");
  assert(isRingOutOfBounds([20, 20], 50, 1280, 720) === true, "oob left/top");
  assert(isRingOutOfBounds([200, 200], 50, 1280, 720) === false, "in bounds");
});

test("keymap.qtKeyToCode and eventToQtKeyName", () => {
  assert(qtKeyToCode("Space") === "Space", "Space");
  assert(qtKeyToCode("Escape") === "Escape", "Escape");
  assert(qtKeyToCode("G") === "KeyG", "G");
  const ok = eventToQtKeyName({ code: "KeyK", ctrlKey: false, altKey: false, metaKey: false, shiftKey: false });
  assert(ok.ok && ok.key === "K", "valid key K");
  const bad = eventToQtKeyName({ code: "KeyW", ctrlKey: true, altKey: false, metaKey: false, shiftKey: false });
  assert(!bad.ok && bad.reason.length > 0, "reject Ctrl+W");
});

test("keyboard handler: Escape always works; Space/G/R ignore repeat & text/number inputs", () => {
  let estop = 0;
  let toggle = 0;
  let bm = 0;
  let rth = 0;
  const handler = createKeyHandler(
    () => ({ emergency_stop: "Escape", toggle_tracking: "Space", blackbox_bookmark: "G", rth_toggle: "R", capturingKey: false }),
    {
      onEmergencyStop: () => { estop += 1; },
      onToggleTracking: () => { toggle += 1; },
      onBlackboxBookmark: () => { bm += 1; },
      onToggleRth: () => { rth += 1; },
    }
  );
  const numInp = document.getElementById("dummyNumInput");
  const btn = document.getElementById("dummyBtn");

  // Escape inside number input still triggers estop
  handler({ code: "Escape", target: numInp, repeat: false, preventDefault() {}, stopPropagation() {} });
  assert(estop === 1, "Escape in input");

  // Space & R inside number input are ignored
  handler({ code: "Space", target: numInp, repeat: false, preventDefault() {}, stopPropagation() {} });
  handler({ code: "KeyR", target: numInp, repeat: false, preventDefault() {}, stopPropagation() {} });
  assert(toggle === 0 && rth === 0, "Space/R ignored in number input");

  // Space on button triggers toggle, repeat ignored
  handler({ code: "Space", target: btn, repeat: false, preventDefault() {}, stopPropagation() {} });
  handler({ code: "Space", target: btn, repeat: true, preventDefault() {}, stopPropagation() {} });
  assert(toggle === 1, "Space once, repeat ignored");

  // G on button triggers bookmark
  handler({ code: "KeyG", target: btn, repeat: false, preventDefault() {}, stopPropagation() {} });
  assert(bm === 1, "G bookmark");

  // R on button triggers RTH toggle once, repeat ignored
  handler({ code: "KeyR", target: btn, repeat: false, preventDefault() {}, stopPropagation() {} });
  handler({ code: "KeyR", target: btn, repeat: true, preventDefault() {}, stopPropagation() {} });
  assert(rth === 1, "R toggle RTH once, repeat ignored");
});

const listEl = document.getElementById("selftestList");
const sumEl = document.getElementById("selftestSummary");
const badgeEl = document.getElementById("selftestBadge");

let passed = 0;
for (const r of results) {
  if (r.ok) passed += 1;
  const li = document.createElement("li");
  li.textContent = `${r.ok ? "PASS" : "FAIL"} — ${r.name}${r.ok ? "" : `: ${r.msg}`}`;
  li.style.color = r.ok ? "#30D158" : "#FF453A";
  listEl.appendChild(li);
}

const allOk = passed === results.length;
sumEl.className = `alert-box ${allOk ? "alert-ok" : "alert-critical"}`;
sumEl.textContent = `${passed}/${results.length} öz-test geçti.`;
badgeEl.className = `badge ${allOk ? "badge-ok" : "badge-crit"}`;
badgeEl.textContent = allOk ? "TÜMÜ GEÇTİ" : "HATA VAR";
