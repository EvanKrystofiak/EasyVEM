/* EasyVEM - the viewer page: controls, the linked views and the strip. */
(function () {
  'use strict';
  const E = window.EV, el = E.el;
  const KEYS = [['Scroll', 'Next or previous slice; with Shift, ten at a time'], ['Ctrl + scroll, + and −', 'Zoom'], ['Drag', 'Move the view'], ['Click', 'Mark a place; the other views go there'],
    ['Arrow keys', 'Next or previous slice of the view last pointed at'], ['S', 'Switch between the two volumes shown last'], ['N and B', 'Next and previous place worth a look'], ['0', 'Show everything']];

  E.pages.viewer = function (app, d) {
    const r = d.result;
    const bar = el('div', { class: 'viewBar' }), box = el('div', { class: 'viewBox vol' }), note = el('div', { class: 'viewNote', role: 'status' });
    const page = el('div', { class: 'viewer' }, bar, box);
    let view = null, strip = null, dead = false, timer = 0, sync = () => {}, fields = () => {};
    const say = (t) => { note.textContent = t || ''; note.style.display = t ? '' : 'none'; };
    box.append(note); say('Opening the volume…');

    /** Fetches what is loaded by now; again and again until everything is. */
    async function poll() {
      clearTimeout(timer);
      if (dead) return;
      let im;
      try { im = await E.get('planes', { id: d.id }); } catch (e) {
        if (dead) return;
        say(e.message);
        if (e.offline) app.offline(); else timer = setTimeout(poll, 3000);
        return;
      }
      if (dead) return;
      const marks = (x) => [x.src, x.out, x.rep, x.den, x.sha, x.eve].map((f) => (f ? f.stamp : '')).join('/');
      if (view && marks(view.im) !== marks(im)) close();
      if (view) { view.im = im; view.draw(); } else start(im);
      const files = [im.eve, im.sha, im.den, im.out, im.rep, im.src].filter(Boolean), bad = files.find((x) => x.error), part = files.reduce((a, x) => a + x.loaded, 0) / files.length;
      say(bad ? 'Loading stopped: ' + bad.error : part < 1 ? `Loading side views, ${Math.floor(100 * part)}%` : '');
      if (!bad && part < 1) timer = setTimeout(poll, 600);
    }
    function close() {
      app.views[d.id] = view.v;
      view.destroy(); view.gl0.remove(); view.canvas.remove(); view = null;
      if (strip) { strip.ro.disconnect(); strip.remove(); strip = null; }
    }
    function start(im) {
      view = page.view = new E.VolumeViewer(box, d, im, app.views[d.id], { move: () => { if (strip) strip.draw(); fields(); }, note: say, lost: poll });
      controls(im);
      strip = E.strip(r, d.repair, d.shape[0], (z) => view.goTo('z', z, true), () => view.v.p[2]);
      page.append(strip);
      if (E.num(app.target)) {                   // sent here by a slice number on another page: show it close up
        view.resize(); view.goTo('z', app.target);
        view.v.s = Math.max(view.v.s, 2.4 * view.fitScale()); view.v.c[2] = (view.v.p[2] + 0.5) * view.u[2]; view.draw();
      }
      app.target = null;
    }

    function controls(im) {
      const v = view.v, change = (c) => { view.set(c); sync(); };
      const show = E.segs([im.eve && ['eve', 'Evened', 'Without curtains and charging. Switch with S'], im.sha && ['sha', 'Sharpened', 'Switch with S'], im.den && ['den', 'Denoised', 'Switch with S'], im.rep && ['rep', 'Repaired', 'Double slices taken apart. Switch with S'], im.out && ['out', 'Aligned', 'Switch with S'], ['src', 'Source', im.out ? 'Switch with S' : null], im.out && ['both', 'Both', 'Side by side with the source']], v.show, (k) => change({ show: k }), 'Volume');
      const lay = E.segs([['all', 'All'], ['z', 'XY'], ['y', 'XZ'], ['x', 'YZ']], v.layout, (k) => change({ layout: k }), 'Views');
      const range = (k, name) => el('input', { type: 'range', min: 0, max: 255, value: v[k], 'aria-label': name, title: name, oninput: (e) => { const x = +e.target.value; change(k === 'lo' ? { lo: Math.min(x, view.v.hi - 1) } : { hi: Math.max(x, view.v.lo + 1) }); } });
      const lo = range('lo', 'Black point'), hi = range('hi', 'White point');
      const num = ['X', 'Y', 'Slice'].map((name, i) => el('input', { type: 'number', min: 0, max: view.n[i] - 1, 'aria-label': name, onchange: (e) => { if (e.target.value !== '') view.goTo('xyz'[i], +e.target.value, true); } }));
      const tick = (k, name, tip) => el('label', { title: tip }, el('input', { type: 'checkbox', checked: v[k], onchange: (e) => view.set({ [k]: e.target.checked }) }), name);
      sync = () => { show.show(view.v.show); lay.show(view.v.layout); lo.value = view.v.lo; hi.value = view.v.hi; };
      fields = () => num.forEach((f, i) => { if (document.activeElement !== f) f.value = view.v.p[i]; });
      bar.replaceChildren(show, lay,
        el('div', { class: 'group' }, ['X', 'Y', 'Slice'].map((name, i) => el('label', null, name, num[i]))),
        el('div', { class: 'group' }, el('span', { class: 'small dim' }, 'Contrast'), lo, hi, el('button', { class: 'small', onclick: () => { view.autoContrast(); change({}); } }, 'Auto')),
        el('div', { class: 'group', style: 'gap:10px' }, tick('flip', 'Invert'), tick('cross', 'Cross', 'Lines through the marked voxel')),
        el('div', { class: 'group' }, el('button', { class: 'small', title: 'Show everything (0)', onclick: () => view.fit() }, 'Fit'), el('button', { class: 'small', title: 'Save this view as a picture', onclick: () => view.save() }, 'Save'),
          el('button', { class: 'small', 'aria-label': 'Keys and mouse', title: 'Keys and mouse', onclick: () => app.dialog('Keys and mouse', el('dl', { class: 'keys' }, KEYS.map(([k, t]) => [el('dt', null, k), el('dd', null, t)])), [['Close', true, true]]) }, '?')));
      const bin = Math.max(im.src.bin, im.out ? im.out.bin : 1);
      if (bin > 1) bar.append(el('span', { class: 'small warnText', title: 'The volume is larger than the free memory allows. XY is shown in full.' }, `XZ and YZ at 1/${bin} resolution`));
      fields();
    }
    const key = (e) => {
      const t = e.target;
      if (!view || e.ctrlKey || e.metaKey || e.altKey || document.querySelector('dialog') || (t.tagName === 'INPUT' && t.type !== 'checkbox')) return;
      const k = e.key.toLowerCase();
      if (k === 's') { view.swap(); sync(); } else if (k === 'n') strip.jump(1); else if (k === 'b') strip.jump(-1); else if (!view.key(e)) return;
      e.preventDefault();
    };
    document.addEventListener('keydown', key);
    page.full = true;
    page.leave = () => { dead = true; clearTimeout(timer); document.removeEventListener('keydown', key); if (view) close(); E.noTip(); };
    poll();
    return page;
  };
})();
