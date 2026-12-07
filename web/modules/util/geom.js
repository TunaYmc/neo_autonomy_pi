/** Pure coordinate & geometry transforms between client pixels and real frame space. */

export function clientToFrame(clientX, clientY, rect, frameW, frameH) {
  if (!rect || rect.width <= 0 || rect.height <= 0 || frameW <= 0 || frameH <= 0) {
    return null;
  }
  const rx = Math.max(0, Math.min(rect.width, clientX - rect.left));
  const ry = Math.max(0, Math.min(rect.height, clientY - rect.top));
  return {
    fx: (rx / rect.width) * frameW,
    fy: (ry / rect.height) * frameH,
  };
}

export function frameToCanvas(fx, fy, canvasW, canvasH, frameW, frameH) {
  if (frameW <= 0 || frameH <= 0) return { x: 0, y: 0 };
  return {
    x: (fx / frameW) * canvasW,
    y: (fy / frameH) * canvasH,
  };
}

export function clampRadius(radiusPx, minPx, maxPx) {
  const r = Math.round(Number(radiusPx) || 0);
  return Math.max(minPx, Math.min(maxPx, r));
}

export function isRingOutOfBounds(center, radiusPx, frameW, frameH) {
  if (!center || frameW <= 0 || frameH <= 0) return false;
  const [cx, cy] = center;
  return (
    cx - radiusPx < 0 ||
    cy - radiusPx < 0 ||
    cx + radiusPx > frameW ||
    cy + radiusPx > frameH
  );
}
