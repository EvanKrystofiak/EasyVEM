/* EasyVEM - the pages except the viewer. Each is (app) -> DOM element; `tick` refreshes live parts. */
(function () {
  'use strict';
  const E = window.EV, el = E.el, F = E.fmt;
  const P = E.pages = {};

  // ------------------------------------------------------------------ widgets (as in EasyStitch)
  const card = (title, aside, ...body) => el('section', { class: 'card' }, title && el('div', { class: 'cardHead' }, el('h3', null, title), aside), body);
  const kv = (rows) => el('table', { class: 'kv' }, rows.map(([k, v]) => el('tr', null, el('th', null, k), el('td', null, v))));
  const facts = (items) => el('div', { class: 'facts' }, items.filter(Boolean).map((i) => el('div', { class: 'fact' + (i.accent ? ' accent' : '') },
    el('div', { class: 'factLabel' }, i.label), el('div', { class: 'factValue' }, i.value), i.sub && el('div', { class: 'factSub', title: i.sub }, i.sub))));
  const grid = (head, rows) => el('div', { class: 'gridWrap' }, el('table', { class: 'grid compact' }, el('thead', null, el('tr', null, head.map((h) => el('th', null, h)))), el('tbody', null, rows)));
  const badge = (t, c) => el('span', { class: 'badge ' + (c || 'kind') }, t);
  const head = (title, ...sub) => el('div', { class: 'pageHead' }, el('h1', { class: 'pageTitle' }, title), el('div', { class: 'subtitle' }, sub));
  const check = (kind, text) => el('div', { class: 'check ' + kind }, el('div', { class: 'checkIcon', 'aria-hidden': 'true' }, { warn: '!', ok: '✓' }[kind]), el('div', null, text));
  const dims = (d) => `${F.int(d.shape[2])} × ${F.int(d.shape[1])} × ${F.int(d.shape[0])}`;
  /** A row of buttons of which one is on; .show(key) changes which. */
  E.segs = (list, now, pick, label) => {
    const box = el('div', { class: 'group', role: 'group', 'aria-label': label });
    box.show = (v) => box.replaceChildren(...list.filter(Boolean).map(([k, n, tip]) => el('button', { class: 'seg' + (k === v ? ' on' : ''), title: tip, 'aria-pressed': String(k === v), onclick: () => pick(k) }, n)));
    box.show(now);
    return box;
  };

  // ------------------------------------------------------------------ welcome
  P.welcome = (app) => el('div', { class: 'welcome' },
    el('div', { class: 'dropZone', role: 'button', tabindex: 0, onclick: () => app.chooseFolder(), onkeydown: (e) => { if (e.key === 'Enter') app.chooseFolder(); } },
      el('img', { src: 'easyvem.svg', alt: '', width: 72 }), el('h2', null, app.state.folder ? 'No volumes found in this folder' : 'Open a folder with volumes'),
      el('div', null, 'Subfolders are searched too.')),
    el('div', { class: 'formatList' },
      el('div', { class: 'card' }, el('h3', null, 'MRC'), el('p', { class: 'dim' }, 'Volumes exported by Atlas 3D, and stacks from IMOD.')),
      el('div', { class: 'card' }, el('h3', null, 'TIFF'), el('p', { class: 'dim' }, 'One file with many pages, or a folder with one image per slice.')),
      el('div', { class: 'card' }, el('h3', null, 'OME-Zarr'), el('p', { class: 'dim' }, 'Volumes in .zarr folders.'))),
    el('p', { class: 'center dim small' }, E.copyright));

  // ------------------------------------------------------------------ overview
  /** Slice numbers in a sentence become links into the viewer. */
  function linked(app, text) {
    const m = text.match(/\b[Ss]lices? (\d+(?: to \d+)?(?:, \d+(?: to \d+)?)*)/);
    if (!m) return text;
    const from = m.index + m[0].length - m[1].length, out = [text.slice(0, from)];
    m[1].split(', ').forEach((part, i) => {
      const [a, b] = part.split(' to ').map(Number);
      out.push(i ? ', ' : '', el('button', { class: 'linkBtn zlink', title: 'Show in the viewer', onclick: () => app.show(Math.round((a + (b === undefined ? a : b)) / 2)) }, part));
    });
    return [...out, text.slice(from + m[1].length)];
  }
  P.overview = function (app, d) {
    const r = d.result, v = d.voxel_nm, scores = (r && r.left_out) || {}, s = scores[Object.keys(scores)[0]];
    const edge = [2, 1, 0].map((a, i) => (v[i] ? F.len(d.shape[a] * v[i]) : null));
    const preview = card(null, null, el('button', { class: 'linkBtn', style: 'display:block;width:100%', title: 'Open the viewer', onclick: () => app.go('viewer') },
      el('img', { class: 'previewImg', src: '/api/preview?' + new URLSearchParams({ id: d.id, v: (app.item() || {}).stamp || '' }), alt: 'Middle slice' })),
    el('div', { class: 'previewNote dim' }, `Middle slice${d.aligned ? ', aligned' : ''}`));
    const change = (a, b) => `${a.toFixed(2)} → ${b.toFixed(2)} px`, judged = 'before and after, on data left out of the fit';
    const right = el('div', null, facts([
      { label: 'Size', value: dims(d), sub: edge.every(Boolean) ? edge.join(' × ') : 'X × Y × slices' },
      { label: 'Voxel size', value: v.some(Boolean) ? v.map((x) => (x ? +x.toPrecision(4) : '?')).join(' × ') + ' nm' : 'Not recorded', sub: v.every(Boolean) ? 'X × Y × Z' : 'Can be set when aligning' },
      s && { label: 'Y jitter between slices', value: change(s.source.frame_y, s.lines.frame_y), sub: judged, accent: true },
      s && { label: 'X jitter between slices', value: change(s.source.frame_x, s.lines.frame_x), sub: judged, accent: true },
      r && r.agreement && { label: 'Estimated error left', value: `${r.agreement.error_y.toFixed(2)} px in Y`, sub: `${r.agreement.error_x.toFixed(2)} px in X`, accent: true },
      r && { label: 'Largest correction', value: `${r.largest.toFixed(1)} px`, sub: r.face && r.face.reference ? 'slow drift taken from what surrounds the face' : r.trend === 'remove' ? 'slow drift straightened' : 'slow drift kept' },
    ]), el('div', { class: 'btnRow' }, el('button', { class: 'primary bigAction', onclick: () => app.go('viewer') }, 'Open the viewer'),
      !r && el('button', { class: 'bigAction', onclick: () => app.go('align', d.id) }, 'Align this volume…')));
    const about = card('Source', null, kv([['File', d.path], ['Type', d.source], ['Pixels', d.dtype]]));
    const page = el('div', { class: 'page' }, head(d.name, badge('EM', 'em'), r ? badge('aligned', 'good') : badge('not aligned yet', 'unk')), el('div', { class: 'overviewGrid' }, preview, right));
    if (!r) { page.append(about); return page; }
    const px = (x) => el('td', null, x.toFixed(3) + ' px'), rows = [];
    for (const [k, m] of Object.entries(scores)) {
      for (const [key, name] of [['source', 'Source'], ['frames', 'Whole-slice shifts'], ['lines', 'Shifts and scan-line motion']]) {
        rows.push(el('tr', null, el('td', null, k), el('td', null, name), px(m[key].frame_y), px(m[key].frame_x), el('td', null, m[key].bands_off.toFixed(1) + '%')));
      }
    }
    const fix = d.repair, busy = app.busy(d.id);
    const start = (what) => async () => { if (await app.act(what, { id: d.id })) app.go('align'); };
    const startRepair = start('repair'), dn = d.denoise, seen = dn ? dn.detail_kept.filter((k) => k.kept !== null) : [];
    const pct = (v) => Math.round(100 * Math.min(1, Math.max(0, v))) + '%';
    const quiet = el('button', { class: dn ? 'small' : '', disabled: busy || !d.aligned, onclick: start('denoise') }, dn ? 'Reduce again' : 'Reduce noise');
    const noise = card('Noise', dn && quiet, el('p', { class: 'hint', style: 'margin-top:0' }, `A small network learns from this volume alone to tell tissue from noise, and writes a file of its own. ${fix || dn ? '' : 'Repair double slices first, if there are any. '}Takes about half an hour on a GPU. Measure gray values in the volume without noise reduction.`),
      !dn ? el('div', { class: 'btnRow' }, quiet) : [dn.old && check('warn', 'The volume it was made from has changed since. Reduce noise again to include that.'),
        kv([['Noise before', `${dn.noise_before.toFixed(2)} gray values`], ['Error left', dn.error_after === null || dn.error_after === undefined ? `below ${(dn.error_below || 0).toFixed(2)} gray values: too small against this noise to be measured` : `${dn.error_after.toFixed(2)} gray values`], ['Made from', dn.source]]),
        seen.length ? grid(['Size of detail', ...seen.map((k) => `${k.period_px[0]}–${k.period_px[1]} px`)], [el('tr', null, el('td', null, 'Kept'), seen.map((k) => el('td', null, pct(k.kept))))]) : null,
        el('p', { class: 'hint' }, seen.length ? 'Judged on slices that were held back from learning. Finer detail is too weak against the noise to be measured this way; the lines below test it.'
          : 'Judged on slices that were held back from learning. In this volume the noise outweighs the tissue at every size up to 50 px, so how much detail is kept cannot be measured from the slices themselves; the lines below test it.'),
        dn.faint_lines && grid(['Test line, 3 px wide, kept', 'In three slices', 'In one slice only', 'Seen in the next slice', 'Without tissue around'],
          dn.faint_lines.map((q) => el('tr', null, el('td', null, q.strength === 1 ? 'As strong as the noise' : `${q.strength} times the noise`), [q.three, q.alone, q.ghost, q.empty].map((v) => el('td', null, v === null ? '–' : pct(v)))))),
        dn.faint_lines && el('p', { class: 'hint' }, 'Faint lines were drawn into real slices and looked for afterwards. Real detail spans several slices; what is in one slice only is treated partly as noise. In empty areas the network expects nothing and gives up faint detail sooner.')]);
    const sh = d.sharpen, deg = (a) => `${Math.round(a)}°${Math.abs(a - 90) < 15 ? ' (near Y)' : a < 15 || a > 165 ? ' (near X)' : ''}`, px2 = (v) => v.toFixed(2);
    const crisp = el('button', { class: sh ? 'small' : '', disabled: busy || !dn, onclick: start('sharpen') }, sh ? 'Sharpen again' : 'Sharpen');
    const sharp = card('Sharpness', sh && crisp, el('p', { class: 'hint', style: 'margin-top:0' }, 'Thin membranes should be as wide in one direction as in any other. Where they are not, the microscope blurred one direction more. That extra blur is measured on the membranes and taken out of the denoised volume, into a file of its own. Takes about ten minutes on a GPU.'),
      !sh ? [el('div', { class: 'btnRow' }, crisp), !dn && el('p', { class: 'hint' }, 'Reduce the noise first: sharpening a noisy volume sharpens its noise.')] : [sh.old && check('warn', 'The denoised volume has changed since. Sharpen again to include that.'),
        kv([['Extra blur found', `${sh.blur_px2.first === sh.blur_px2.last ? px2(sh.blur_px2.middle) : px2(sh.blur_px2.first) + ' px² in the first slice, ' + px2(sh.blur_px2.last)} px² across ${deg(sh.axis_deg)}`],
          ['Thin membranes across it', `${sh.wide.before.toFixed(2)} → ${sh.wide.after.toFixed(2)} px wide`], ['Across the other direction', `${sh.narrow.before.toFixed(2)} → ${sh.narrow.after.toFixed(2)} px wide`],
          ['What is not tissue', `${sh.noise_before.toFixed(2)} → ${sh.noise_after.toFixed(2)} gray values`], ['Made from', sh.source]]),
        el('p', { class: 'hint' }, 'Widths are at half height, of the thinner quarter of the membranes. Undoing blur also strengthens what the noise reduction left behind; that is the last number. Blur that is the same in all directions cannot be measured from the volume and stays.')]);
    const ev = d.even, want = { curtains: 'auto', brightness: d.even && d.even.brightness_evened ? 'even' : 'keep' }, g = (v) => (Math.abs(v) >= 100 ? Math.round(v) : v.toFixed(2));
    const wish = (k, list, label) => { const s = E.segs(list, want[k], (x) => { want[k] = x; s.show(x); }, label); s.className = 'btnRow'; return s; };
    const evenBtn = el('button', { class: ev ? 'small' : '', disabled: busy || !d.aligned, onclick: async () => { if (await app.act('even', { id: d.id, ...want })) app.go('align'); } }, ev ? 'Remove again' : 'Remove curtains and charging');
    const choices = el('div', { class: 'evenChoices' },
      el('div', { class: 'opt' }, el('div', null, 'Curtains'), wish('curtains', [['auto', 'Remove if found'], ['remove', 'Remove'], ['keep', 'Keep']], 'Curtains')),
      el('div', { class: 'opt' }, el('div', null, 'Broad brightness'), wish('brightness', [['even', 'Even out'], ['keep', 'Keep']], 'Broad brightness')));
    const flat = card('Curtains and charging', null, el('p', { class: 'hint', style: 'margin-top:0' }, 'Curtains are stripes that the ion beam leaves down the cut face. Charging, on frozen samples above all, lays broad bright and dark clouds over the face that follow no tissue. Both are taken out of the latest volume, into a file of its own. Curtains are told from tissue by how straight they are. Clouds cannot be told from tissue that is brighter here and darker there, so choose Even out only for a volume with charging. Takes about ten minutes on a GPU.'),
      ev && [ev.old && check('warn', 'The volume it was made from has changed since, or a later one was made. Remove again to include that.'),
        kv([['Curtains', ev.curtains_removed ? `${g(ev.curtains)} gray values removed; straight stripes were ${ev.striped.before.toFixed(1)} times as strong as leaning detail, now ${ev.striped.after.toFixed(1)}` : `left in: ${g(ev.curtains)} gray values against ${g(ev.detail)} of detail`],
          ['Broad brightness', `${ev.brightness_evened ? 'evened out' : 'left as it is'}: ${g(ev.brightness)} gray values over more than ${Math.round(ev.broad_px)} px, ${(ev.brightness / ev.detail).toFixed(1)} times the detail`],
          ['Made from', ev.source]]),
        el('p', { class: 'hint' }, 'Brightness that changes over less than that distance is kept, so membranes and the edges of organelles stay. What is lost is how bright a large organelle is against its surroundings: measure gray values in a volume whose brightness was kept.')],
      choices, el('div', { class: 'btnRow' }, evenBtn));
    const again = el('button', { class: fix ? 'small' : '', disabled: busy || !d.aligned, onclick: startRepair }, fix ? 'Repair again' : 'Repair double slices');
    const rows2 = ((fix && fix.slices) || []).map((s) => el('tr', null, el('td', null, el('button', { class: 'linkBtn zlink', title: 'Show in the viewer', onclick: () => app.show(s.slice) }, s.slice)), el('td', null, Math.abs(s.step_px).toFixed(1) + ' px'),
      el('td', null, Math.round(100 * Math.min(s.share, 1 - s.share)) + '%'), el('td', null, `${s.blur_left.before.toFixed(1)} → ${s.blur_left.after.toFixed(1)} px²`), el('td', null, Math.round(100 * s.from_neighbors) + '%')));
    const double = card('Double slices', fix && again, el('p', { class: 'hint', style: 'margin-top:0' }, 'Where the image jumped, an exported slice can be two displaced images in one. Repair separates them, into a file of its own; the aligned volume stays as it is.'),
      !fix ? el('div', { class: 'btnRow' }, again) : rows2.length ? [grid(['Slice', 'Images apart', 'Weaker image', 'Blur along Y', 'From neighbors'], rows2),
        el('p', { class: 'hint' }, 'Blur is tested with detail from one neighbor only and measured against the other. From neighbors: their weight in the repaired slice.')] : check('ok', 'None found that repair would improve'),
      fix && (fix.not_confirmed || []).length ? el('p', { class: 'hint' }, linked(app, `Slices ${fix.not_confirmed.join(', ')} may be double too, but their neighbors did not confirm a repair. They stay as they are.`)) : null);
    page.append(el('div', { class: 'twoCol' },
      card('Needs a look', null, el('div', { class: 'checkList' }, (r.flags || []).length ? r.flags.map((f) => check('warn', linked(app, f))) : check('ok', 'Nothing flagged'))),
      card('Accuracy', d.report && el('a', { href: '/report?id=' + d.id, target: '_blank', rel: 'noopener', class: 'small' }, 'Full report'), grid(['Slices apart', 'Correction', 'Y jitter', 'X jitter', 'Bands off > 1 px'], rows),
        el('p', { class: 'hint' }, 'Motion was found on one half of each slice and judged on the other half, which that fit never saw.'))),
    double, noise, sharp, flat, el('div', { class: 'twoCol' }, about, card('Files', el('button', { class: 'small', onclick: () => app.reveal() }, 'Open folder'),
      el('p', { class: 'small dim', style: 'margin:0 0 8px;word-break:break-all' }, d.output), kv(d.outputs.map((f) => [f.name, F.bytes(f.bytes)])))));
    return page;
  };

  // ------------------------------------------------------------------ align
  P.align = function (app) {
    const st = app.state, f = app.form || (app.form = app.newForm()), o = f.options;
    const usable = st.volumes.filter((m) => !m.error);
    const btn = el('button', { class: 'primary bigAction' }), note = el('span', { class: 'dim' });
    const chosen = () => usable.filter((m) => f.ids.has(m.id) && !app.busy(m.id));
    const update = () => {
      const c = chosen(), need = c.reduce((a, m) => a + m.raw, 0) * o.formats.length, here = f.output === st.output && E.num(st.free), tight = here && need > st.free;
      btn.disabled = !c.length || !o.formats.length;
      btn.textContent = c.length ? `Align ${F.plural(c.length, 'volume')}` : 'Choose a volume';
      note.className = tight ? 'errText' : 'dim';
      note.textContent = !o.formats.length ? 'Choose at least one file type.' : c.length ? `Needs up to ${F.bytes(need)}${here ? `; ${F.bytes(st.free)} free` : ''}.${tight ? ' There may not be enough space.' : ''}` : '';
    };
    btn.onclick = async () => {
      const c = chosen(), redo = f.output === app.state.output ? c.filter((m) => m.done) : [];
      if (redo.length && !(await app.confirm('Replace earlier results?', `${redo.map((m) => m.name).join(' and ')} ${redo.length === 1 ? 'has' : 'have'} been aligned into this folder before. The earlier files are replaced once the new ones are complete.`, 'Replace'))) return;
      btn.disabled = true;
      const r = await app.act('align', { ids: c.map((m) => m.id), output: f.output, options: o });
      if (r) { app.form = null; app.render(); } else update();
    };
    const picks = usable.map((m) => {
      const busy = app.busy(m.id);
      return el('label', { class: 'pick' }, el('input', { type: 'checkbox', checked: f.ids.has(m.id) && !busy, disabled: busy, onchange: (e) => { if (e.target.checked) f.ids.add(m.id); else f.ids.delete(m.id); update(); } }),
        el('span', { class: 'grow' }, m.name, el('span', { class: 'dim' }, `  ${dims(m)}`)), el('span', { class: 'small ' + (m.done && !busy ? 'okText' : 'dim') }, busy ? 'in the queue' : m.done ? 'aligned' : 'not aligned yet'));
    });
    const out = el('input', { type: 'text', value: f.output, 'aria-label': 'Results folder', spellcheck: 'false', oninput: (e) => { f.output = e.target.value; update(); } });
    const browse = async () => { const p = await app.folderDialog('Choose the results folder', f.output, 'Use this folder'); if (p) { f.output = out.value = p; update(); } };
    const opt = (name, body, hint) => el('div', { class: 'opt' }, el('div', null, name), body, hint && el('div', { class: 'hint' }, hint));
    const type = (k, n) => el('label', { class: 'check2' }, el('input', { type: 'checkbox', checked: o.formats.includes(k), onchange: (e) => { o.formats = ['mrc', 'tiff', 'zarr'].filter((q) => (q === k ? e.target.checked : o.formats.includes(q))); update(); } }), n);
    const choose = (k, list, label) => { const s = E.segs(list, o[k], (x) => { o[k] = x; s.show(x); }, label); s.className = 'btnRow'; return s; };
    const jobs = el('div');
    const page = el('div', { class: 'page' }, head('Align'), jobs,
      el('div', { class: 'twoCol' }, card('Volumes', null, picks), card('Options', null,
        opt('Results folder', el('div', { class: 'btnRow', style: 'flex-wrap:nowrap' }, out, el('button', { onclick: browse }, 'Browse…')), 'Each volume gets its own folder inside.'),
        opt('File types', el('div', { class: 'btnRow', style: 'gap:18px' }, type('mrc', 'MRC'), type('tiff', 'TIFF'), type('zarr', 'Zarr')), 'MRC opens in IMOD and Fiji, TIFF in Fiji, Zarr in napari and Python.'),
        opt('Slow drift', choose('trend', [['keep', 'Keep'], ['remove', 'Straighten']], 'Slow drift'), 'Slow drift and tissue that really leans look the same. Straighten removes both.'),
        opt('Voxel size', el('div', { class: 'btnRow voxelRow' }, ['X', 'Y', 'Z'].map((a, i) => el('input', { type: 'number', min: 0, step: 'any', placeholder: a, 'aria-label': `Voxel size in ${a}, nm`, value: o.voxel[i], onchange: (e) => { o.voxel[i] = e.target.value; } })), 'nm'), 'Leave empty to use the recorded size. Applies to every volume chosen here.'),
        opt('Compute on', choose('device', [['auto', 'GPU if there is one'], ['cpu', 'CPU only']], 'Compute on'), 'The result is the same. The CPU is much slower.'),
        opt('Threads', el('input', { type: 'number', min: 1, max: st.cores, value: o.workers, 'aria-label': 'Number of threads', onchange: (e) => { o.workers = +e.target.value; } }), `This computer has ${st.cores}. Alignment runs at low priority.`))),
      el('div', { class: 'startRow' }, btn, note));
    update();
    page.tick = () => drawJobs(app, jobs);
    page.tick();
    return page;
  };

  function drawJobs(app, box) {
    const all = app.state.jobs;
    const stop = async (j, run) => { if (!run || (await app.confirm(`Stop the ${j.noun}?`, `${j.name} will have to start over. Any earlier result is kept.`, 'Stop'))) app.act('cancel', { job: j.id }); };
    box.replaceChildren(...(all.length ? [card('Progress', null, all.map((j) => {
      const run = j.state === 'running', now = j.stages.filter((s) => s.percent !== null).pop();
      const say = { waiting: 'Waiting for its turn', running: j.remaining ? F.about(j.remaining) + ' left' : 'Starting', done: `Done in ${F.time(j.elapsed)}`, cancelled: 'Cancelled', failed: 'Failed' }[j.state];
      const key = 'log' + j.id;
      return el('div', { class: 'job' }, el('div', { class: 'jobHead' }, el('div', null, el('strong', null, j.name), j.kind === 'align' ? '' : '  ' + j.noun, el('span', { class: j.state === 'failed' ? 'errText' : j.state === 'done' ? 'okText' : 'dim' }, '   ' + say)),
        run || j.state === 'waiting' ? el('button', { class: 'small', onclick: () => stop(j, run) }, 'Cancel')
          : j.state === 'done' ? el('button', { class: 'small', onclick: () => app.select(j.volume, 'overview') }, 'Show result') : null),
      run && el('div', { class: 'bar', role: 'progressbar', 'aria-valuenow': Math.round(j.percent), 'aria-valuemin': 0, 'aria-valuemax': 100, 'aria-label': 'Progress of ' + j.name }, el('div', { style: `width:${j.percent}%` })),
      run && el('div', { class: 'stages' }, j.stages.map((s) => el('div', { class: 'stage' + (s === now && s.percent < 100 ? ' now' : s.percent === 100 ? ' done' : '') }, s.label, el('span', null, s.percent === null ? '' : s.percent === 100 ? '✓' : s.percent + '%')))),
      j.error && el('div', { class: 'notice' }, j.error),
      j.log.length ? el('details', { open: app.openLogs.has(key), ontoggle: (e) => { if (e.target.open) app.openLogs.add(key); else app.openLogs.delete(key); } }, el('summary', null, 'Details'), el('pre', { class: 'log' }, j.log.join('\n'))) : null);
    }))] : []));
    for (const p of box.querySelectorAll('.log')) p.scrollTop = p.scrollHeight;
  }
})();
