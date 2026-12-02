// Line chart of a running total over the flight, one point per photo.
// Plain SVG, no library. The dashboard gives it the numbers and is told which
// photo the pointer is on. Colors come from dashboard.css (.plot-*).
"use strict";

const FLIGHTCHART = {
  PAD: { top: 14, right: 10, bottom: 22, left: 30 },

  // zero-based y axis with three to five round steps and a little headroom
  axis(max) {
    const rough = Math.max(max, 1) / 4;
    const mag = 10 ** Math.floor(Math.log10(rough));
    const norm = rough / mag;
    const step = Math.max(1, (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10) * mag);
    let top = Math.ceil(max / step) * step;
    if (top <= max) top += step;
    const ticks = [];
    for (let v = 0; v <= top + step / 1000; v += step) ticks.push(v);
    return { top, ticks };
  },

  // a smooth line through the points that never overshoots them (monotone cubic)
  path(points) {
    const r = (v) => Math.round(v * 10) / 10;
    if (!points.length) return "";
    let d = `M${r(points[0][0])},${r(points[0][1])}`;
    const n = points.length;
    if (n === 1) return d;
    const dx = [], slope = [], tangent = new Array(n);
    for (let i = 0; i < n - 1; i++) {
      dx.push(points[i + 1][0] - points[i][0]);
      slope.push((points[i + 1][1] - points[i][1]) / dx[i]);
    }
    tangent[0] = slope[0];
    tangent[n - 1] = slope[n - 2];
    for (let i = 1; i < n - 1; i++) {
      tangent[i] = slope[i - 1] * slope[i] <= 0 ? 0 : (slope[i - 1] + slope[i]) / 2;
    }
    for (let i = 0; i < n - 1; i++) {
      if (slope[i] === 0) { tangent[i] = 0; tangent[i + 1] = 0; continue; }
      const a = tangent[i] / slope[i], b = tangent[i + 1] / slope[i], s = a * a + b * b;
      if (s > 9) {
        const k = 3 / Math.sqrt(s);
        tangent[i] = k * a * slope[i];
        tangent[i + 1] = k * b * slope[i];
      }
    }
    for (let i = 0; i < n - 1; i++) {
      const [x0, y0] = points[i], [x1, y1] = points[i + 1], h = dx[i] / 3;
      d += `C${r(x0 + h)},${r(y0 + tangent[i] * h)} ${r(x1 - h)},${r(y1 - tangent[i + 1] * h)} ${r(x1)},${r(y1)}`;
    }
    return d;
  },

  // opts: { main: number[], before: number[] | null, slots: number of photos the
  //         x axis has room for, cursor: index | null, picked: index | null, empty: text }
  render(el, opts) {
    const width = el.clientWidth, height = el.clientHeight;
    if (!width || !height) return;
    const count = opts.main.length;
    if (!count) {
      el._chart = null;
      el.innerHTML = '<p class="plot-empty"></p>';
      el.firstChild.textContent = opts.empty || "";
      return;
    }
    const P = this.PAD;
    const innerW = Math.max(width - P.left - P.right, 1);
    const innerH = Math.max(height - P.top - P.bottom, 1);
    const slots = Math.max(opts.slots || 0, count);
    const { top, ticks } = this.axis(Math.max(0, ...opts.main, ...(opts.before || [])));
    const x = (i) => P.left + (slots === 1 ? innerW / 2 : (i / (slots - 1)) * innerW);
    const y = (v) => P.top + innerH - (v / top) * innerH;
    const floor = P.top + innerH;
    const line = (values) => this.path(values.map((v, i) => [x(i), y(v)]));

    let svg = `<svg width="${width}" height="${height}" aria-hidden="true">`;
    for (const t of ticks) {
      svg += `<line class="plot-grid" x1="${P.left}" x2="${width - P.right}" y1="${y(t)}" y2="${y(t)}"/>` +
             `<text class="plot-tick" x="0" y="${y(t)}" dy="-4">${t}</text>`;
    }
    const stroke = line(opts.main);
    svg += `<path class="plot-area" d="${stroke}L${x(count - 1)},${floor}L${x(0)},${floor}Z"/>`;
    if (opts.before) svg += `<path class="plot-before" d="${line(opts.before)}"/>`;
    svg += `<path class="plot-line" d="${stroke}"/>`;

    const every = Math.ceil(slots / Math.min(8, Math.max(2, Math.floor(innerW / 76))));
    for (let i = 0; i < slots; i += every) {
      const anchor = i === 0 ? "start" : x(i) > width - 34 ? "end" : "middle";
      svg += `<text class="plot-tick" x="${x(i)}" y="${height - 4}" text-anchor="${anchor}">Photo ${i + 1}</text>`;
    }
    if (opts.picked !== null && opts.picked !== undefined && opts.picked < count) {
      svg += `<circle class="plot-picked" cx="${x(opts.picked)}" cy="${y(opts.main[opts.picked])}" r="4.5"/>`;
    }
    if (opts.cursor !== null && opts.cursor !== undefined && opts.cursor < count) {
      const cx = x(opts.cursor), cy = y(opts.main[opts.cursor]);
      svg += `<line class="plot-cross" x1="${cx}" x2="${cx}" y1="${P.top}" y2="${floor}"/>` +
             `<rect class="plot-point" x="${cx - 4}" y="${cy - 4}" width="8" height="8"/>`;
    }
    el.innerHTML = svg + "</svg>";
    el._chart = { left: P.left, innerW, slots, count };
  },

  // which photo is under a pointer position, or null when the chart is empty
  indexAt(el, clientX) {
    const c = el._chart;
    if (!c) return null;
    const t = (clientX - el.getBoundingClientRect().left - c.left) / c.innerW;
    return Math.min(c.count - 1, Math.max(0, Math.round(t * (c.slots - 1))));
  },

  // pointer and keyboard: onHover(index or null) while moving, onPick(index) to choose
  attach(el, { onHover, onPick, cursor }) {
    el.addEventListener("pointermove", (e) => onHover(this.indexAt(el, e.clientX)));
    el.addEventListener("pointerleave", () => onHover(null));
    el.addEventListener("blur", () => onHover(null));
    el.addEventListener("click", (e) => {
      const i = this.indexAt(el, e.clientX);
      if (i !== null) onPick(i);
    });
    el.addEventListener("keydown", (e) => {
      const c = el._chart;
      if (!c) return;
      const now = cursor();
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
        e.preventDefault();
        const next = (now === null ? c.count - 1 : now) + (now === null ? 0 : e.key === "ArrowRight" ? 1 : -1);
        onHover(Math.min(c.count - 1, Math.max(0, next)));
      } else if ((e.key === "Enter" || e.key === " ") && now !== null) {
        e.preventDefault();
        onPick(now);
      } else if (e.key === "Escape") {
        onHover(null);
      }
    });
  },
};
