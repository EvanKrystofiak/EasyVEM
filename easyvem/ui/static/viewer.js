/* EasyVEM - linked XY, XZ and YZ views of the source and the aligned volume, drawn by the graphics card.
 * World coordinates are nm (or voxels if no size is known). All panes share one center, one zoom and one marked voxel. */
(function () {
  'use strict';
  const E = window.EV, F = E.fmt;
  // for each pane direction: the axes shown across and down (0 x, 1 y, 2 z) and the one looked along
  const DIR = { z: { name: 'XY', h: 0, v: 1, d: 2 }, y: { name: 'XZ', h: 0, v: 2, d: 1 }, x: { name: 'YZ', h: 1, v: 2, d: 0 } };
  const AXIS = ['x', 'y', 'z'], KEEP = 5e8;
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

  const VS = `#version 300 es
    uniform vec4 box; uniform vec2 size; out vec2 uv;
    void main() { vec2 c = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)); uv = c;
      vec2 p = (box.xy + c * box.zw) / size * 2.0 - 1.0; gl_Position = vec4(p.x, -p.y, 0.0, 1.0); }`;
  const FS = `#version 300 es
    precision highp float; uniform sampler2D img; uniform vec2 gray; uniform float flip; in vec2 uv; out vec4 color;
    void main() { float v = texture(img, uv).r * 255.0; float g = clamp((v - gray.x) / max(gray.y - gray.x, 0.5), 0.0, 1.0);
      if (flip > 0.5 && v > 0.5) g = 1.0 - g; color = vec4(g, g, g, 1.0); }`;

  class VolumeViewer {
    /** d: volume details, im: answer of /api/planes, view: remembered state or null, on: {move, note} */
    constructor(box, d, im, view, on) {
      this.box = box; this.d = d; this.im = im; this.on = on;
      this.n = [im.shape[2], im.shape[1], im.shape[0]];              // x, y, z
      const vx = im.voxel_nm;
      this.known = vx[0] > 0; this.knownZ = vx[2] > 0;
      const u = this.known ? vx[0] : 1;
      this.u = [u, vx[1] > 0 && this.known ? vx[1] : u, this.knownZ && this.known ? vx[2] : u];
      this.planes = new Map(); this.bytes = 0; this.mouse = null; this.step = 1;
      const mid = this.n.map((n) => Math.floor(n / 2));
      this.v = Object.assign({ layout: 'all', show: null, last: null, main: null, p: mid, c: null, s: 0, cross: true, flip: false, lo: null, hi: null }, view || {});
      const best = ['eve', 'sha', 'den', 'rep', 'out', 'src'].filter((k) => im[k]);       // a volume that was made since is shown; one that is gone is not
      if (!im.out) this.v.show = 'src';
      for (const [k, i] of [['show', 0], ['main', 0], ['last', 1]]) if (!im[this.v[k]] && !(k === 'show' && this.v.show === 'both')) this.v[k] = best[i] || 'src';
      if (this.v.last === this.v.show) this.v.last = this.v.show === 'src' ? this.v.main : 'src';
      this.v.p = this.v.p.map((p, a) => clamp(p, 0, this.n[a] - 1));
      if (this.v.lo === null) this.autoContrast();
      this.gl0 = E.el('canvas', { class: 'gl', 'aria-hidden': 'true' });
      this.canvas = E.el('canvas', { tabindex: 0, role: 'application', 'aria-label': 'Volume views. Scroll for the next slice, Ctrl and scroll to zoom, drag to move, click to mark a place. Arrow keys change the slice.' });
      box.append(this.gl0, this.canvas);
      this.g = this.canvas.getContext('2d');
      this.startGL();
      this.layout();
      this.bind();
      this.ro = new ResizeObserver(() => this.resize());
      this.ro.observe(box);
    }
    destroy() {
      this.dead = true; this.ro.disconnect();
      if (this.abort) this.abort.abort();
      const x = this.gl && this.gl.getExtension('WEBGL_lose_context');
      this.planes.clear();
      if (x) x.loseContext();
    }
    startGL() {
      const gl = this.gl = this.gl0.getContext('webgl2', { alpha: false, antialias: false, depth: false });
      if (!gl) { this.on.note('This browser cannot draw the views (WebGL 2 is missing).'); return; }
      const make = (kind, src) => { const s = gl.createShader(kind); gl.shaderSource(s, src); gl.compileShader(s); return s; };
      const p = gl.createProgram();
      gl.attachShader(p, make(gl.VERTEX_SHADER, VS)); gl.attachShader(p, make(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(p); gl.useProgram(p);
      this.at = {}; for (const k of ['box', 'size', 'gray', 'flip']) this.at[k] = gl.getUniformLocation(p, k);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.bindVertexArray(gl.createVertexArray());
      this.gl0.addEventListener('webglcontextlost', (e) => { e.preventDefault(); });
      this.gl0.addEventListener('webglcontextrestored', () => { if (this.dead) return; this.planes.clear(); this.bytes = 0; this.startGL(); this.draw(); });
    }

    // ---------------------------------------------------------------- state
    files() { return !this.im.out ? ['src'] : this.v.show === 'both' ? ['src', this.v.main] : [this.v.show]; }
    layout() {
      const dirs = this.v.layout === 'all' ? ['z', 'y', 'x'] : [this.v.layout], files = this.files(), old = this.panes || [];
      this.panes = [];
      for (const file of files) for (const dir of dirs) this.panes.push({ dir, file });
      for (const p of this.panes) {              // keep what is on screen until the new plane arrives
        const o = old.find((q) => q.dir === p.dir && q.file === p.file) || (files.length === 1 && old.find((q) => q.dir === p.dir));
        if (o) p.shown = o.shown;
      }
      if (!this.panes.some((p) => p.dir === this.active)) this.active = this.panes[0].dir;
    }
    set(change) {
      const l = this.v.layout, w = this.v.show;
      Object.assign(this.v, change);
      if (this.v.show !== w && w !== 'both' && this.v.show !== 'both') this.v.last = w;
      if (this.v.show !== 'src' && this.v.show !== 'both') this.v.main = this.v.show;
      if (this.v.layout !== l || this.v.show !== w) {
        this.layout(); this.place();
        if (this.v.layout !== l || this.v.show === 'both' || w === 'both') this.fit();
      }
      this.draw();
    }
    /** Between the two volumes shown last. */
    swap() { if (this.im.out && this.v.show !== 'both') this.set({ show: this.v.last }); }
    /** The same gray scale for both volumes, so that they can be compared. */
    autoContrast() {
      const [a, b] = this.im.contrast, f = (x) => (this.im.plain ? x : ((x - this.im.limits[0]) * 254) / (this.im.limits[1] - this.im.limits[0]) + 1);
      this.v.lo = f(a); this.v.hi = f(b);
    }
    goTo(axis, i, recenter) {
      const a = AXIS.indexOf(axis), q = clamp(Math.round(i), 0, this.n[a] - 1);
      if (q !== this.v.p[a]) this.step = q > this.v.p[a] ? 1 : -1;
      this.v.p[a] = q;
      if (recenter && this.v.c) for (const p of this.panes) {
        const d = DIR[p.dir], across = d.h === a ? 'w' : d.v === a ? 'h' : null;
        if (across && p.box && Math.abs((q + 0.5) * this.u[a] - this.v.c[a]) * this.v.s > 0.46 * p.box[across]) { this.v.c[a] = (q + 0.5) * this.u[a]; break; }
      }
      this.draw();
    }

    // ---------------------------------------------------------------- geometry
    resize() {
      const r = this.box.getBoundingClientRect();
      this.dpr = window.devicePixelRatio || 1;
      for (const c of [this.gl0, this.canvas]) { c.width = Math.max(1, Math.round(r.width * this.dpr)); c.height = Math.max(1, Math.round(r.height * this.dpr)); }
      this.place();
      if (!this.v.c) this.fit(); else { this.paint(); }            // at once: resizing cleared the canvases
    }
    /** Of the ways to share the space, the one that shows the volume largest. */
    place() {
      const cols = (n, y, h) => Array.from({ length: n }, (_, i) => [i / n, y, 1 / n, h]), rows = (n) => Array.from({ length: n }, (_, i) => [0, i / n, 1, 1 / n]), n = this.panes.length;
      const ways = n === 6 ? [[...cols(3, 0, 0.5), ...cols(3, 0.5, 0.5)]] : n === 3 ? [cols(3, 0, 1), [[0, 0, 0.5, 1], [0.5, 0, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5]], rows(3)] : n === 2 ? [cols(2, 0, 1), rows(2)] : [cols(1, 0, 1)];
      let best = 0, win = ways[0];
      for (const w of ways) { this.cut(w); const s = this.fitScale(); if (s > best * 1.02) { best = s; win = w; } }
      this.cut(win);
    }
    cut(cells) {
      const W = this.canvas.width, H = this.canvas.height, g = Math.max(1, Math.round(this.dpr || 1));
      this.panes.forEach((p, i) => { p.cell = cells[i]; });
      for (const p of this.panes) {
        const [x, y, w, h] = p.cell, x0 = Math.round(x * W), y0 = Math.round(y * H), x1 = Math.round((x + w) * W), y1 = Math.round((y + h) * H);
        p.box = { x: x0 + (x0 ? g : 0), y: y0 + (y0 ? g : 0), w: Math.max(1, x1 - x0 - (x0 ? g : 0)), h: Math.max(1, y1 - y0 - (y0 ? g : 0)) };
      }
    }
    size(a) { return this.n[a] * this.u[a]; }
    fitScale() { return 0.96 * Math.min(...this.panes.map((p) => Math.min(p.box.w / this.size(DIR[p.dir].h), p.box.h / this.size(DIR[p.dir].v)))); }
    fit() { this.v.c = [0, 1, 2].map((a) => this.size(a) / 2); this.v.s = this.fitScale(); this.draw(); }
    /** screen position of world coordinate w of axis a in pane p */
    sx(p, w) { return p.box.x + p.box.w / 2 + (w - this.v.c[DIR[p.dir].h]) * this.v.s; }
    sy(p, w) { return p.box.y + p.box.h / 2 + (w - this.v.c[DIR[p.dir].v]) * this.v.s; }
    paneAt(x, y) { return this.panes.find((p) => p.box && x >= p.box.x && x < p.box.x + p.box.w && y >= p.box.y && y < p.box.y + p.box.h); }
    world(p, x, y) { return [this.v.c[DIR[p.dir].h] + (x - p.box.x - p.box.w / 2) / this.v.s, this.v.c[DIR[p.dir].v] + (y - p.box.y - p.box.h / 2) / this.v.s]; }
    zoom(f, x, y) {
      const p = x === undefined ? null : this.paneAt(x, y), s = clamp(this.v.s * f, this.fitScale() / 3, (24 * this.dpr) / Math.min(...this.u));
      if (p) {                                   // what is under the pointer stays there
        const [a, b] = this.world(p, x, y), d = DIR[p.dir];
        this.v.s = s;
        this.v.c[d.h] = a - (x - p.box.x - p.box.w / 2) / s; this.v.c[d.v] = b - (y - p.box.y - p.box.h / 2) / s;
      } else {                                   // from the keyboard: the marked place moves to the middle
        this.v.s = s; this.v.c = this.v.p.map((q, a) => (q + 0.5) * this.u[a]);
      }
      this.draw();
    }
    pan(p, dx, dy) {
      const d = DIR[p.dir], c = this.v.c;
      c[d.h] = clamp(c[d.h] - dx / this.v.s, 0, this.size(d.h)); c[d.v] = clamp(c[d.v] - dy / this.v.s, 0, this.size(d.v));
      this.draw();
    }
    mark(p, x, y) {
      const d = DIR[p.dir], w = this.world(p, x, y), a = Math.floor(w[0] / this.u[d.h]), b = Math.floor(w[1] / this.u[d.v]);
      if (a < 0 || b < 0 || a >= this.n[d.h] || b >= this.n[d.v]) return;
      this.goTo(AXIS[d.h], a); this.goTo(AXIS[d.v], b);
    }

    // ---------------------------------------------------------------- input
    bind() {
      const c = this.canvas, ptr = new Map();
      let moved = 0, pinch = 0, hold = null, roll = 0;
      const at = (e) => { const r = c.getBoundingClientRect(); return [(e.clientX - r.left) * this.dpr, (e.clientY - r.top) * this.dpr]; };
      const spread = () => { const [a, b] = [...ptr.values()]; return Math.hypot(a[0] - b[0], a[1] - b[1]); };
      c.addEventListener('pointerdown', (e) => { if (e.button > 1) return; const p = at(e); c.setPointerCapture(e.pointerId); ptr.set(e.pointerId, p); hold = this.paneAt(...p); moved = 0; if (ptr.size === 2) { pinch = spread(); moved = 99; } });
      c.addEventListener('pointermove', (e) => {
        const p = at(e), o = ptr.get(e.pointerId), over = this.paneAt(...p);
        this.mouse = p; if (over && !ptr.size) this.active = over.dir;
        if (!o) { this.overlay(); return; }
        ptr.set(e.pointerId, p);
        if (ptr.size === 2) { const [a, b] = [...ptr.values()], n = spread(); if (pinch > 0) this.zoom(n / pinch, (a[0] + b[0]) / 2, (a[1] + b[1]) / 2); pinch = n; return; }
        moved += Math.hypot(p[0] - o[0], p[1] - o[1]);
        if (moved > 4 * this.dpr && hold) { c.classList.add('drag'); this.pan(hold, p[0] - o[0], p[1] - o[1]); }
      });
      const up = (e) => { if (ptr.delete(e.pointerId) && !ptr.size) { c.classList.remove('drag'); if (e.type === 'pointerup' && moved <= 4 * this.dpr && hold) this.mark(hold, ...at(e)); hold = null; } };
      c.addEventListener('pointerup', up); c.addEventListener('pointercancel', up);
      c.addEventListener('pointerleave', () => { this.mouse = null; this.overlay(); });
      c.addEventListener('wheel', (e) => {
        e.preventDefault();
        const p = at(e), q = this.paneAt(...p), dy = (e.deltaY || e.deltaX) * (e.deltaMode ? 33 : 1);
        if (!q) return;
        if (e.ctrlKey || e.metaKey) { this.zoom(Math.exp(-dy * 0.0022), ...p); return; }
        if (Math.sign(dy) !== Math.sign(roll)) roll = 0;
        roll += dy;                              // a mouse wheel gives 100 per notch, a touchpad many small steps
        const n = Math.abs(dy) >= 100 ? Math.round(dy / 100) || Math.sign(dy) : Math.trunc(roll / 40);
        if (n) { roll = 0; const a = AXIS[DIR[q.dir].d]; this.goTo(a, this.v.p[DIR[q.dir].d] + n * (e.shiftKey ? 10 : 1), true); }
      }, { passive: false });
    }
    key(e) {                                     // true if the key was used
      const d = DIR[this.active].d, n = e.shiftKey ? 10 : 1;
      if (e.key === 'ArrowRight' || e.key === 'ArrowDown' || e.key === 'PageDown') this.goTo(AXIS[d], this.v.p[d] + n, true);
      else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp' || e.key === 'PageUp') this.goTo(AXIS[d], this.v.p[d] - n, true);
      else if (e.key === '+' || e.key === '=') this.zoom(1.3);
      else if (e.key === '-') this.zoom(1 / 1.3);
      else if (e.key === '0') this.fit();
      else return false;
      return true;
    }

    // ---------------------------------------------------------------- planes
    /** Parts of the plane a pane needs now. */
    need(p) {
      const d = DIR[p.dir], info = this.im[p.file], i = this.v.p[d.d];
      const bin = p.dir === 'z' ? 1 : info.bin, per = Math.min(this.u[d.h], this.u[d.v]) * bin;       // XY planes always come in full
      const k = clamp(Math.floor(Math.log2(1 / (this.v.s * per)) + 0.35), 0, 8);
      const t = this.im.tile * bin * 2 ** k, parts = [];
      const span = (c, half, u, n) => [clamp(Math.floor((c - half) / u / t), 0, Math.ceil(n / t) - 1), clamp(Math.floor((c + half) / u / t), 0, Math.ceil(n / t) - 1)];
      const [x0, x1] = span(this.v.c[d.h], p.box.w / 2 / this.v.s, this.u[d.h], this.n[d.h]), [y0, y1] = span(this.v.c[d.v], p.box.h / 2 / this.v.s, this.u[d.v], this.n[d.v]);
      // while a file is loading, its side views are fetched again now and then
      const age = p.dir === 'z' || info.loaded >= 1 ? 'full' : Math.floor(info.loaded * 25);
      for (let ty = y0; ty <= y1; ty++) for (let tx = x0; tx <= x1; tx++) parts.push({ file: p.file, axis: p.dir, i: bin > 1 ? Math.floor(i / bin) * bin : i, k, tx, ty, t, stamp: info.stamp, age });
      return parts;
    }
    name(q) { return [q.stamp, q.file, q.axis, q.i, q.k, q.tx, q.ty, q.age].join('/'); }
    have(q) { const n = this.name(q), r = this.planes.get(n); if (r) { this.planes.delete(n); this.planes.set(n, r); } return r; }
    async fetch(q) {
      const r = await fetch('/api/plane?' + new URLSearchParams({ id: this.d.id, v: q.file, stamp: q.stamp, axis: q.axis, i: q.i, k: q.k, tx: q.tx, ty: q.ty }), { signal: this.abort.signal });
      if (!r.ok) { const x = new Error('gone'); x.gone = true; throw x; }
      const [w, h, per] = r.headers.get('X-Size').split(',').map(Number), data = new Uint8Array(await r.arrayBuffer());
      if (this.dead || !this.gl) return;
      const gl = this.gl, tex = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, w, h, 0, gl.RED, gl.UNSIGNED_BYTE, data);
      for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, k, gl.CLAMP_TO_EDGE);
      this.planes.set(this.name(q), { tex, w, h, per, data }); this.bytes += 2 * w * h;
      for (const [n, o] of this.planes) { if (this.bytes < KEEP) break; gl.deleteTexture(o.tex); this.bytes -= 2 * o.w * o.h; this.planes.delete(n); }
    }
    /** Every pane fetches one part at a time and always the newest wish, so fast scrolling never piles up requests. */
    pump(p) {
      if (p.busy || this.dead || this.stuck || !p.box) return;
      this.abort = this.abort || new AbortController();
      const need = this.need(p), miss = need.filter((q) => !this.have(q));
      let next = miss[0];
      if (!miss.length) {
        if (!p.shown || this.name(p.shown[0]) !== this.name(need[0]) || p.shown.length !== need.length) { p.shown = need; this.draw(); }
        const d = DIR[p.dir], other = this.v.last, ahead = [];
        if (this.im[other] && this.v.show !== 'both') ahead.push(...need.map((q) => ({ ...q, file: other, stamp: this.im[other].stamp, age: p.dir === 'z' || this.im[other].loaded >= 1 ? 'full' : Math.floor(this.im[other].loaded * 25) })));
        for (let j = 1; j <= 3; j++) ahead.push(...need.map((q) => ({ ...q, i: q.i + j * this.step * (p.dir === 'z' ? 1 : this.im[p.file].bin) })).filter((q) => q.i >= 0 && q.i < this.n[d.d]));
        next = ahead.find((q) => !this.have(q));
      }
      if (!next) return;
      p.busy = true;
      this.fetch(next).then(() => { p.busy = false; this.draw(); }, (e) => {
        p.busy = false;
        if (this.dead || e.name === 'AbortError') return;
        this.stuck = true;                       // the file changed, or another window took its place
        setTimeout(() => { this.stuck = false; if (!this.dead) this.on.lost(); }, 1500);
      });
    }

    // ---------------------------------------------------------------- drawing
    draw() {
      if (this.queued || this.dead) return;
      this.queued = true;
      requestAnimationFrame(() => { this.queued = false; if (!this.dead) this.paint(); });
    }
    paint() {
      if (!this.v.c || !this.gl) return;
      const gl = this.gl, W = this.canvas.width, H = this.canvas.height;
      gl.disable(gl.SCISSOR_TEST); gl.viewport(0, 0, W, H); gl.clearColor(0.227, 0.255, 0.314, 1); gl.clear(gl.COLOR_BUFFER_BIT); gl.clearColor(0.07, 0.082, 0.106, 1);
      gl.enable(gl.SCISSOR_TEST);
      gl.uniform2f(this.at.size, W, H); gl.uniform2f(this.at.gray, this.v.lo, this.v.hi); gl.uniform1f(this.at.flip, this.v.flip ? 1 : 0);
      for (const p of this.panes) {
        this.pump(p);
        const d = DIR[p.dir], b = p.box, now = this.need(p), parts = now.every((q) => this.have(q)) ? now : [...(p.shown || []), ...now];
        if (parts === now) p.shown = now;
        gl.scissor(b.x, H - b.y - b.h, b.w, b.h); gl.clear(gl.COLOR_BUFFER_BIT);
        for (const q of parts) {
          const t = this.have(q);
          if (!t) continue;
          const x0 = this.sx(p, q.tx * q.t * this.u[d.h]), y0 = this.sy(p, q.ty * q.t * this.u[d.v]);
          const w = t.w * t.per * this.u[d.h] * this.v.s, h = t.h * t.per * this.u[d.v] * this.v.s;
          gl.bindTexture(gl.TEXTURE_2D, t.tex);
          const big = this.v.s * Math.min(this.u[d.h], this.u[d.v]) * t.per >= 3;          // show the true voxels when they are large
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, big ? gl.NEAREST : gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
          gl.uniform4f(this.at.box, x0, y0, w, h);
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        }
      }
      this.overlay();
      if (this.on.move) this.on.move(this.v);
    }
    overlay() {
      if (!this.v.c || !this.dpr) return;
      const g = this.g, r = this.dpr, W = this.canvas.width, H = this.canvas.height;
      g.clearRect(0, 0, W, H);
      const text = (s, x, y, align) => { g.font = `600 ${13 * r}px "Segoe UI", sans-serif`; g.textAlign = align || 'left'; g.textBaseline = 'top'; const w = g.measureText(s).width; g.fillStyle = 'rgba(18,21,27,.78)'; g.fillRect(align === 'right' ? x - w - 12 * r : x, y, w + 12 * r, 22 * r); g.fillStyle = '#e7ebf2'; g.fillText(s, align === 'right' ? x - 6 * r : x + 6 * r, y + 3 * r); };
      for (const p of this.panes) {
        const d = DIR[p.dir], b = p.box, shown = p.shown && p.shown[0], i = shown ? (shown.file === p.file && Math.abs(shown.i - this.v.p[d.d]) < this.im[p.file].bin ? this.v.p[d.d] : shown.i) : this.v.p[d.d];
        g.save(); g.beginPath(); g.rect(b.x, b.y, b.w, b.h); g.clip();
        if (this.v.cross) {
          const x = Math.round(this.sx(p, (this.v.p[d.h] + 0.5) * this.u[d.h])) + 0.5, y = Math.round(this.sy(p, (this.v.p[d.v] + 0.5) * this.u[d.v])) + 0.5, gap = 14 * r;
          for (const [col, w] of [['rgba(0,0,0,.45)', 3 * r], ['#3ad9c7', r]]) {
            g.strokeStyle = col; g.lineWidth = w; g.globalAlpha = col[0] === '#' ? 0.75 : 1;
            g.beginPath(); g.moveTo(x, b.y); g.lineTo(x, y - gap); g.moveTo(x, y + gap); g.lineTo(x, b.y + b.h); g.moveTo(b.x, y); g.lineTo(x - gap, y); g.moveTo(x + gap, y); g.lineTo(b.x + b.w, y); g.stroke();
          }
          g.globalAlpha = 1;
        }
        const file = shown ? shown.file : p.file;
        text(`${d.name}  ${this.im.out ? { src: 'Source', out: 'Aligned', rep: 'Repaired', den: 'Denoised', sha: 'Sharpened', eve: 'Evened' }[file] + '  ' : ''}${p.dir === 'z' ? 'slice' : AXIS[d.d]} ${i}`, b.x + 8 * r, b.y + 8 * r);
        if (!shown) { g.fillStyle = '#9aa3b2'; g.font = `${14 * r}px "Segoe UI", sans-serif`; g.textAlign = 'center'; g.fillText('Loading…', b.x + b.w / 2, b.y + b.h / 2); }
        this.scaleBar(g, b);
        const m = this.mouse;
        if (m && this.paneAt(...m) === p) text(this.readout(p, m), b.x + 8 * r, b.y + b.h - 30 * r);
        g.restore();
      }
    }
    readout(p, m) {
      const d = DIR[p.dir], w = this.world(p, ...m), q = [...this.v.p];
      q[d.h] = Math.floor(w[0] / this.u[d.h]); q[d.v] = Math.floor(w[1] / this.u[d.v]);
      if (q.some((v, a) => v < 0 || v >= this.n[a])) return `${Math.round((100 * this.v.s * this.u[0]) / 1)}%`;
      let gray = '';
      for (const part of p.shown || []) {
        const t = this.have(part);
        if (!t) continue;
        const x = Math.floor((q[d.h] - part.tx * part.t) / t.per), y = Math.floor((q[d.v] - part.ty * part.t) / t.per);
        if (x < 0 || y < 0 || x >= t.w || y >= t.h) continue;
        const v = t.data[y * t.w + x], [a, b] = (this.im[part.file] && this.im[part.file].limits) || this.im.limits;
        gray = v === 0 ? '  not imaged' : `  gray ${this.im.plain ? v : +(a + ((v - 1) * (b - a)) / 254).toPrecision(4)}`;
      }
      return `x ${q[0]}  y ${q[1]}  slice ${q[2]}${gray}  ${Math.round(100 * this.v.s * this.u[0])}%`;
    }
    scaleBar(g, b) {
      const r = this.dpr, per = 1 / this.v.s, want = Math.min(120 * r, b.w / 4) * per, e = 10 ** Math.floor(Math.log10(want));
      const len = [5, 2, 1].map((m) => m * e).find((l) => l <= want), w = len / per, s = this.known ? F.len(len) : `${+len.toPrecision(3)} px`;
      g.font = `600 ${12 * r}px "Segoe UI", sans-serif`;
      const bw = Math.max(w, g.measureText(s).width) + 16 * r, x = b.x + b.w - 8 * r - bw, y = b.y + b.h - 8 * r;
      g.fillStyle = 'rgba(18,21,27,.7)'; g.fillRect(x, y - 32 * r, bw, 32 * r);
      g.fillStyle = '#fff'; g.fillRect(x + (bw - w) / 2, y - 10 * r, w, 3 * r);
      g.textAlign = 'center'; g.textBaseline = 'alphabetic'; g.fillText(s, x + bw / 2, y - 16 * r);
    }
    save() {
      const m = this.mouse; this.mouse = null; this.paint();
      const c = E.el('canvas', { width: this.canvas.width, height: this.canvas.height }), g = c.getContext('2d');
      g.drawImage(this.gl0, 0, 0); g.drawImage(this.canvas, 0, 0);       // same task as the drawing, so the picture is still there
      this.mouse = m;
      c.toBlob((b) => {
        const [x, y, z] = this.v.p, a = E.el('a', { href: URL.createObjectURL(b), download: `${this.d.name}_x${x}_y${y}_slice${z}.png` });
        a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000);
      }, 'image/png');
    }
  }
  E.VolumeViewer = VolumeViewer;
})();
