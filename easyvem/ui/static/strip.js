/* EasyVEM - the strip below the views: the whole stack from first to last slice, with the correction of every slice
 * and the places worth a look. Drag in it to move through the stack. */
(function () {
  'use strict';
  const E = window.EV, el = E.el;
  const LINES = [['shift_y', 'Y shift of the slice', '#12a594'], ['within', 'Y motion within the slice', '#d9772f']];

  /** r: result of the alignment or null; fixed: what was repaired or null; n: slices; go(z): called while dragging; at(): the slice shown now */
  E.strip = function (r, fixed, n, go, at) {
    const canvas = el('canvas', { tabindex: 0, role: 'slider', 'aria-label': 'Slice', 'aria-valuemin': 0, 'aria-valuemax': n - 1 });
    const places = [];
    for (const p of (r && r.places) || []) for (const s of p.slices) places.push({ kind: p.kind, a: s[0], b: s[1] });
    for (const s of (fixed && fixed.slices) || []) places.push({ kind: 'repaired double slice', a: s.slice, b: s.slice, fixed: true });
    places.sort((p, q) => p.a - q.a || p.b - q.b);
    const mid = (p) => Math.round((p.a + p.b) / 2);
    const count = el('span', { class: 'dim' });
    const jump = (dir) => {
      const z = at(), all = places.map(mid).filter((m) => (dir > 0 ? m > z : m < z));
      if (all.length) go(dir > 0 ? Math.min(...all) : Math.max(...all));
    };
    const legend = el('div', { class: 'legend' }, r ? LINES.map(([, name, c]) => el('span', null, el('i', { style: 'background:' + c }), name)) : el('span', null, 'Slices'),
      places.some((p) => !p.fixed) ? el('span', null, el('i', { class: 'box', style: 'background:#e3b341' }), 'Worth a look') : null,
      places.some((p) => p.fixed) ? el('span', null, el('i', { class: 'box', style: 'background:#6ea8ff' }), 'Repaired') : null);
    const box = el('div', { class: 'strip' + (r ? '' : ' flat') }, el('div', { class: 'stripHead' }, legend, places.length ? el('div', { class: 'btnRow' }, count,
      el('button', { class: 'small', title: 'Previous place (B)', onclick: () => jump(-1) }, '◀ Previous'), el('button', { class: 'small', title: 'Next place (N)', onclick: () => jump(1) }, 'Next ▶')) : null), canvas);

    const pad = { l: 44, r: 14, t: 8, b: 20 };
    let lo = 0, hi = 1, hover = null;
    if (r) { for (const [k] of LINES) for (const v of r[k]) { lo = Math.min(lo, v); hi = Math.max(hi, v); } }
    const step = [0.5, 1, 2, 5, 10, 20, 50, 100, 200].find((s) => (hi - lo) / s <= 4) || 500;
    lo = Math.floor(lo / step) * step; hi = Math.ceil(hi / step) * step;

    box.draw = () => {
      const c = canvas.getBoundingClientRect(), d = window.devicePixelRatio || 1;
      if (!c.width) return;
      if (canvas.width !== Math.round(c.width * d) || canvas.height !== Math.round(c.height * d)) { canvas.width = Math.round(c.width * d); canvas.height = Math.round(c.height * d); }
      const g = canvas.getContext('2d'), w = c.width, h = c.height, z = at();
      g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, h);
      const X = (i) => pad.l + ((i + 0.5) / n) * (w - pad.l - pad.r), y0 = pad.t, y1 = h - pad.b, Y = (v) => y1 - ((v - lo) / (hi - lo)) * (y1 - y0);
      g.font = '11px "Segoe UI", sans-serif'; g.fillStyle = '#9aa3b2'; g.textBaseline = 'middle';
      if (r) {
        g.textAlign = 'right'; g.lineWidth = 1;
        for (let v = lo; v <= hi + 1e-9; v += step) {
          const y = Math.round(Y(v)) + 0.5;
          g.strokeStyle = Math.abs(v) < 1e-9 ? '#3a4150' : '#2a303b'; g.beginPath(); g.moveTo(pad.l, y); g.lineTo(w - pad.r, y); g.stroke();
          if (v === lo || v === hi || (Math.abs(v) < 1e-9 && Y(lo) - y > 12 && y - Y(hi) > 12)) g.fillText(`${+v.toFixed(1)}${v === hi ? ' px' : ''}`, pad.l - 6, y);
        }
        for (const [k, , col] of LINES) { g.strokeStyle = col; g.lineWidth = 1.5; g.lineJoin = 'round'; g.beginPath(); r[k].forEach((v, i) => (i ? g.lineTo(X(i), Y(v)) : g.moveTo(X(i), Y(v)))); g.stroke(); }
      } else { g.strokeStyle = '#3a4150'; g.beginPath(); g.moveTo(pad.l, y1 - 3); g.lineTo(w - pad.r, y1 - 3); g.stroke(); }
      for (const p of [...places.filter((q) => !q.fixed), ...places.filter((q) => q.fixed)]) g.fillStyle = p.fixed ? '#6ea8ff' : '#e3b341', g.fillRect(X(p.a) - 1.5, y1 + 1, Math.max(3, X(p.b) - X(p.a) + 3), 4);
      g.fillStyle = '#9aa3b2'; g.textAlign = 'center';
      const gap = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000].find((s) => n / s <= 14) || 10000;
      for (let i = 0; i < n; i += gap) if (Math.abs(X(i) - X(z)) > 26) g.fillText(i, X(i), h - 6);
      if (hover !== null) { g.strokeStyle = 'rgba(231,235,242,.35)'; g.lineWidth = 1; g.beginPath(); g.moveTo(X(hover), y0); g.lineTo(X(hover), y1); g.stroke(); }
      g.strokeStyle = '#e7ebf2'; g.lineWidth = 2; g.beginPath(); g.moveTo(X(z), y0 - 4); g.lineTo(X(z), y1 + 5); g.stroke();
      g.fillStyle = '#e7ebf2'; g.font = '600 12px "Segoe UI", sans-serif'; g.fillText(z, X(z), h - 6);
      canvas.setAttribute('aria-valuenow', z);
      const here = places.filter((p) => z >= p.a && z <= p.b);
      count.textContent = here.length ? [...new Set(here.map((p) => p.kind))].join(', ') : `${places.length} places`;
    };
    const slice = (e) => { const c = canvas.getBoundingClientRect(); return Math.min(n - 1, Math.max(0, Math.floor(((e.clientX - c.left - pad.l) / (c.width - pad.l - pad.r)) * n))); };
    let down = false;
    canvas.addEventListener('pointerdown', (e) => { down = true; canvas.setPointerCapture(e.pointerId); go(slice(e)); });
    canvas.addEventListener('pointermove', (e) => {
      hover = slice(e);
      if (down) go(hover);
      const on = places.filter((p) => hover >= p.a && hover <= p.b).map((p) => `${p.kind}: ${p.a === p.b ? p.a : p.a + ' to ' + p.b}`);
      E.tip(e, [`Slice ${hover}`, ...(r ? LINES.map(([k, name]) => `${r[k][hover].toFixed(2)} px  ${name}`) : []), ...on].join('\n'));
      box.draw();
    });
    const end = () => { down = false; };
    canvas.addEventListener('pointerup', end); canvas.addEventListener('pointercancel', end);
    canvas.addEventListener('pointerleave', () => { hover = null; E.noTip(); box.draw(); });
    box.jump = jump;
    box.ro = new ResizeObserver(() => box.draw()); box.ro.observe(canvas);
    return box;
  };
})();
