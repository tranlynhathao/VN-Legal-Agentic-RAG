// The corpus as blocks: one per document, its area the number of its articles, its column the year.

/** Rectangles [x, y, w, h] filling a w-by-h box, areas in proportion to `sizes` (largest first), as square as they come. */
export function squarify(sizes, x, y, w, h) {
  const out = [], total = sizes.reduce((a, b) => a + b, 0), scale = (w * h) / total;
  let i = 0;
  while (i < sizes.length) {
    const side = Math.min(w, h);
    let row = 0, n = 0, best = Infinity;
    while (i + n < sizes.length) {
      const next = row + sizes[i + n] * scale;
      const worst = Math.max((side * side * sizes[i] * scale) / next ** 2, next ** 2 / (side * side * sizes[i + n] * scale));
      if (worst > best) break;
      (best = worst), (row = next), (n += 1);
    }
    const thick = row / side;
    let along = 0;
    for (let k = 0; k < n; k += 1) {
      const len = (sizes[i + k] * scale) / thick;
      out.push(w <= h ? [x + along, y, len, thick] : [x, y + along, thick, len]);
      along += len;
    }
    if (w <= h) (y += thick), (h -= thick);
    else (x += thick), (w -= thick);
    i += n;
  }
  return out;
}

/**
 * Places for all documents in a wall of the given size, y counted up from the base line. A year is as wide as the square
 * root of its articles, and so as high: every article gets the same area everywhere.
 */
export function lay(years, articles, width, height) {
  const byYear = new Map();
  years.forEach((y, i) => byYear.set(y, [...(byYear.get(y) ?? []), i]));
  const list = [...byYear].sort((a, b) => a[0] - b[0]).map(([year, docs]) => ({ year, docs, sum: docs.reduce((s, i) => s + articles[i], 0) }));
  const roots = list.reduce((s, c) => s + Math.sqrt(c.sum), 0), high = Math.sqrt(Math.max(...list.map((c) => c.sum)));
  const places = new Array(years.length), columns = [];
  let x = 0;
  for (const { year, docs, sum } of list) {
    const w = (width * Math.sqrt(sum)) / roots, h = (height * Math.sqrt(sum)) / high;
    docs.sort((a, b) => articles[b] - articles[a]);
    squarify(docs.map((i) => articles[i]), x, 0, w, h).forEach((r, k) => (places[docs[k]] = r));
    columns.push({ year, x, w, h, docs });
    x += w;
  }
  return { places, columns };
}

const TINTS = ["#b3bcc7", "#d8a13a", "#ffffff"], LIT = "#9b1c1c", EDGE = "#5b6470"; // in force, partly in force, not yet in force

export function createMosaic(canvas, data, { height, onHover }) {
  const pen = canvas.getContext("2d"), still = matchMedia("(prefers-reduced-motion: reduce)");
  const years = data.day.map((d) => +d.slice(0, 4));
  const names = new Map(data.name.map((n, i) => [n.toLowerCase(), i])), ids = new Map(data.id.map((n, i) => [n, i]));
  let places = [], columns = [], wide = 0, high = 0, lit = new Map(), links = [], asked = 0;

  function block([x, y, w, h], grow = 0) {
    const gap = w * h < 30 ? 0.25 : 0.5;
    pen.rect(x + gap - grow, high - y - h + gap - grow, Math.max(0.6, w - 2 * gap) + 2 * grow, Math.max(0.6, h - 2 * gap) + 2 * grow);
  }
  const least = ([x, y, w, h], m) => { const W = Math.max(w, m), H = Math.max(h, m); return [x + (w - W) / 2, y + (h - H) / 2, W, H]; };

  function draw() {
    asked = 0;
    const now = performance.now();
    let moving = false;
    pen.setTransform(canvas.width / wide, 0, 0, canvas.width / wide, 0, 0);
    pen.clearRect(0, 0, wide, high);
    pen.globalAlpha = lit.size ? 0.55 : 1;
    TINTS.forEach((tint, s) => {
      pen.fillStyle = tint;
      pen.beginPath();
      places.forEach((r, i) => data.status[i] === s && !lit.has(i) && block(r));
      pen.fill();
      if (s === 2) (pen.strokeStyle = EDGE), (pen.lineWidth = 1), pen.stroke();
    });
    pen.globalAlpha = 1;
    pen.lineWidth = 1.25;
    pen.strokeStyle = EDGE;
    for (const [a, b] of links) {
      const p = middle(a), q = middle(b), up = Math.min(p.y, q.y) - 30 - Math.abs(p.x - q.x) * 0.18;
      pen.beginPath(), pen.moveTo(p.x, p.y), pen.quadraticCurveTo((p.x + q.x) / 2, up, q.x, q.y), pen.stroke();
    }
    for (const [i, at] of lit) {
      const k = still.matches ? 1 : Math.min(1, (now - at) / 180);
      if (k < 1) moving = true;
      pen.beginPath();
      pen.fillStyle = LIT;
      block(least(places[i], 7), 3 * (1 - k));
      pen.fill();
      pen.strokeStyle = "#fff", pen.lineWidth = 1, pen.stroke();
    }
    if (moving) redraw();
  }
  const redraw = () => (asked ||= requestAnimationFrame(draw));
  const middle = (i) => ({ x: places[i][0] + places[i][2] / 2, y: high - places[i][1] - places[i][3] / 2 });

  function size() {
    const w = canvas.clientWidth, h = canvas.clientHeight, dots = Math.min(devicePixelRatio || 1, 3);
    if (!w || !h || (w === wide && h === high && canvas.width === Math.round(w * dots))) return;
    (wide = w), (high = h), (canvas.width = Math.round(w * dots)), (canvas.height = Math.round(h * dots));
    ({ places, columns } = lay(years, data.articles, w, Math.min(h, height(w))));
    canvas.dispatchEvent(new CustomEvent("laid", { detail: columns }));
    draw();
  }
  new ResizeObserver(size).observe(canvas);

  function hit(x, y) {
    const column = columns.find((c) => x >= c.x && x < c.x + c.w), up = high - y;
    if (!column) return -1;
    let best = -1, near = 7;
    for (const i of column.docs) {
      const [a, b, w, h] = places[i], d = Math.hypot(Math.max(a - x, 0, x - a - w), Math.max(b - up, 0, up - b - h));
      if (d < near) (near = d), (best = i);
    }
    return best;
  }
  let shown = -1;
  const show = (i) => {
    if (i === shown) return;
    shown = i;
    links = i < 0 ? [] : (data.changed_by[i] ?? []).map((j) => [i, j]);
    onHover(i, i < 0 ? null : middle(i));
    redraw();
  };
  canvas.addEventListener("pointermove", (e) => e.pointerType === "mouse" && show(hit(e.offsetX, e.offsetY)));
  canvas.addEventListener("pointerleave", (e) => e.pointerType === "mouse" && show(-1));
  canvas.addEventListener("pointerdown", (e) => e.pointerType !== "mouse" && show(hit(e.offsetX, e.offsetY)));

  const find = ({ id, name }) => ids.get(id) ?? names.get(String(name ?? "").toLowerCase());
  return {
    /** Light these documents ({id} or {name}); without `add` the earlier ones go dark. */
    light(docs, add = false) {
      const old = lit;
      if (!add) lit = new Map();
      for (const i of docs.map(find)) if (i !== undefined) lit.set(i, old.get(i) ?? performance.now());
      redraw();
      return lit.size;
    },
    /** Middle of a document's piece, in the canvas. */
    at: (doc) => (find(doc) === undefined ? null : middle(find(doc))),
    pick: (x, y) => hit(x, y),
  };
}
