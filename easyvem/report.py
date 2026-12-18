"""Writes report.html: one self-contained page with numbers, views, curves and flagged slices."""
from __future__ import annotations

import base64
import html
import json

import cv2
import numpy as np

CSS = """
:root{color-scheme:light;--page:#f4f5f7;--surface:#fff;--ink:#191919;--ink2:#666;--line:#dcdfe4;--x:#257de0;--y:#f47230;--warn:#8a5a00}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--page:#101113;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--line:#34373d;--x:#338ced;--y:#e76624;--warn:#e3b341}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 "Segoe UI",system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:28px 22px 60px}h1{font-size:26px;margin:0 0 2px}h2{font-size:18px;margin:34px 0 8px}p{margin:6px 0 12px;max-width:78ch}
.dim{color:var(--ink2)}.card{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:14px 16px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}.tile b{display:block;font-size:26px;font-weight:600}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:6px 10px;border-bottom:1px solid var(--line)}
th:nth-child(-n+2),td:nth-child(-n+2){text-align:left}th{color:var(--ink2);font-weight:500}figure{margin:0 0 16px}figure img{width:100%;display:block;border-radius:4px;image-rendering:pixelated}
figcaption{color:var(--ink2);font-size:13px;margin-bottom:6px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:10px}.pair span{font-size:13px;color:var(--ink2)}
.legend{display:flex;gap:18px;font-size:13px;color:var(--ink2);margin-bottom:4px}.legend i{display:inline-block;width:16px;height:2px;vertical-align:middle;margin-right:6px}
svg{display:block;width:100%;height:auto;touch-action:pan-y}svg text{fill:var(--ink2);font-size:12px}.plot{position:relative}
.tip{position:absolute;pointer-events:none;background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:6px 9px;font-size:13px;display:none;white-space:nowrap}
.tip i{display:inline-block;width:12px;height:2px;vertical-align:middle;margin-right:6px}ul{margin:6px 0;padding-left:20px}details{margin-top:8px}summary{cursor:pointer;color:var(--ink2)}
"""

JS = """
for(const p of document.querySelectorAll('.plot')){const d=JSON.parse(p.dataset.s),s=p.querySelector('svg'),t=p.querySelector('.tip'),c=p.querySelector('.cross');
const show=i=>{i=Math.max(0,Math.min(d.n-1,i));const r=s.getBoundingClientRect(),x=d.l+(d.n>1?i/(d.n-1):0)*(d.w-d.l-d.r);c.setAttribute('x1',x);c.setAttribute('x2',x);c.style.display='';
t.textContent='';const h=document.createElement('div');h.className='dim';h.textContent='Slice '+i;t.append(h);
for(const q of d.s){const e=document.createElement('div'),k=document.createElement('i'),b=document.createElement('strong');k.style.background=`var(--${q.c})`;b.textContent=q.v[i].toFixed(2)+' px ';e.append(k,b,q.n);t.append(e)}
t.style.display='block';const px=x/d.w*r.width;t.style.left=Math.min(px+12,r.width-t.offsetWidth-4)+'px';t.style.top='28px';p.i=i};
const off=()=>{t.style.display='none';c.style.display='none'};
s.addEventListener('pointermove',e=>{const r=s.getBoundingClientRect();show(Math.round(((e.clientX-r.left)/r.width*d.w-d.l)/(d.w-d.l-d.r)*(d.n-1)))});
s.addEventListener('pointerleave',off);s.addEventListener('focus',()=>show(p.i||0));s.addEventListener('blur',off);
s.addEventListener('keydown',e=>{const k={ArrowLeft:-1,ArrowRight:1,PageUp:-25,PageDown:25}[e.key];if(k){e.preventDefault();show((p.i||0)+k)}})}
"""


def _nice(span):
    raw = span / 4
    p = 10 ** np.floor(np.log10(raw))
    return float(next(m * p for m in (1, 2, 5, 10) if m * p >= raw))


def _plot(series, label, w=1120, h=250):
    """Line chart against slice number. ``series``: (name, colour variable, values)."""
    l, r, t, b = 52, 12, 10, 30
    n = len(series[0][2])
    lo, hi = min(float(s[2].min()) for s in series), max(float(s[2].max()) for s in series)
    if hi - lo < 1:
        lo, hi = lo - 0.5, hi + 0.5
    step = _nice(hi - lo)
    lo, hi = np.floor(lo / step) * step, np.ceil(hi / step) * step
    X = lambda i: l + i / max(n - 1, 1) * (w - l - r)
    Y = lambda v: t + (hi - v) / (hi - lo) * (h - t - b)
    out = [f'<svg viewBox="0 0 {w} {h}" tabindex="0" role="img" aria-label="{html.escape(label)}">']
    for v in np.arange(lo, hi + step / 2, step):
        out.append(f'<line x1="{l}" x2="{w - r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="var(--line)"/><text x="{l - 8}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:g}</text>')
    for i in np.arange(0, n, max(1, _nice(n))):
        out.append(f'<text x="{X(i):.1f}" y="{h - 8}" text-anchor="middle">{int(i)}</text>')
    for _, c, v in series:
        out.append(f'<polyline fill="none" stroke="var(--{c})" stroke-width="2" stroke-linejoin="round" points="'
                   + " ".join(f"{X(i):.1f},{Y(a):.1f}" for i, a in enumerate(v)) + '"/>')
    out.append(f'<line class="cross" y1="{t}" y2="{h - b}" stroke="var(--ink2)" style="display:none"/></svg>')
    data = dict(n=n, w=w, l=l, r=r, s=[dict(n=a, c=c, v=np.round(v, 3).tolist()) for a, c, v in series])
    legend = "".join(f'<span><i style="background:var(--{c})"></i>{html.escape(a)}</span>' for a, c, _ in series)
    return (f'<div class="card"><div class="legend"><span>{html.escape(label)}</span>{legend}</div>'
            f'<div class="plot" data-s="{html.escape(json.dumps(data))}">{"".join(out)}<div class="tip"></div></div></div>')


def _img(a):
    big = a.size > 200_000                  # whole-volume views; the enlarged places stay exact
    kind, args = (".jpg", [cv2.IMWRITE_JPEG_QUALITY, 85]) if big else (".png", [cv2.IMWRITE_PNG_COMPRESSION, 9])
    return f"data:image/{'jpeg' if big else 'png'};base64," + base64.b64encode(cv2.imencode(kind, a, args)[1]).decode()


class Views:
    """Side views of the source and the result, collected while the result is written."""

    def __init__(self, vol, n):
        self.vol, (self.nz, self.ny, self.nx) = vol, vol.shape
        self.ys = [int(self.ny * f) for f in (0.3, 0.5, 0.7)]
        self.xs = [int(self.nx * f) for f in (0.3, 0.5, 0.7)]
        mk = lambda: (np.zeros((self.nz, len(self.ys), self.nx), np.float32), np.zeros((self.nz, self.ny, len(self.xs)), np.float32))
        self.before, self.after = mk(), mk()

    def add(self, z, source, result):
        for (xz, yz), a in ((self.before, source), (self.after, result)):
            xz[z], yz[z] = a[self.ys], a[:, self.xs]

    def range(self):
        v = self.before[0]
        return np.percentile(v, (0.3, 99.7))

    def gray(self, a):
        lo, hi = self.range()
        return np.clip((a - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)

    def pick(self, jitter, size=220, count=3):
        """Places to show enlarged: the slices with the most motion, where the tissue has most detail."""
        out, j = [], jitter.copy()
        half = size // 2
        for _ in range(count):
            z = int(np.clip(np.argmax(j), min(half, self.nz // 2), max(self.nz - half, self.nz // 2)))
            j[max(0, z - size):z + size] = -1
            best = None
            for i in range(len(self.xs)):
                a = self.before[1][max(0, z - half):z + half, :, i]
                for y in range(0, max(1, self.ny - size), 40):
                    d = float(np.abs(np.diff(a[:, y:y + size], axis=1)).mean())
                    if best is None or d > best[0]:
                        best = (d, i, y)
            out.append((max(0, z - half), min(self.nz, z + half), best[1], best[2], min(self.ny, best[2] + size)))
        return out


def _pair(a, b, caption):
    return (f'<figure class="card"><figcaption>{html.escape(caption)}</figcaption><div class="pair"><div><span>Source</span><img alt="Source" src="{_img(a)}"></div>'
            f'<div><span>Aligned</span><img alt="Aligned" src="{_img(b)}"></div></div></figure>')


def runs(z, gap=1):
    """'3, 7 to 9' from a list of slice numbers."""
    z, out = sorted(int(v) for v in z), []
    for v in z:
        if out and v - out[-1][1] <= gap:
            out[-1][1] = v
        else:
            out.append([v, v])
    return ", ".join(str(a) if a == b else f"{a} to {b}" for a, b in out)


def places(found, res, agree):
    """Slices worth a look, for the viewer: [{kind, slices: [[first, last], ...]}]."""
    n, y = len(res.correction), res.correction[:, 1:]
    stretch, shift = np.ptp(y, axis=1), np.abs(y.mean(1))
    big = np.flatnonzero((stretch > max(2, 6 * np.median(stretch))) | (shift > max(2, 6 * np.median(shift))))
    copy = np.isin(np.arange(n), found["repeated"])
    out = [("Large motion", big[~copy[big]], 8), ("Repeated slices", found["repeated"], 1), ("Blank slices", found["blank"], 1),
           ("Soft slices", found["soft"], 2), ("Halves disagree", disagree(res, agree), 2)]
    return [dict(kind=k, slices=[[int(g[0]), int(g[-1])] for g in np.split(np.asarray(z), np.flatnonzero(np.diff(z) > gap) + 1)]) for k, z, gap in out if len(z)]


def disagree(res, agree):
    per = agree["per_slice"]
    return res.used[per > max(0.5, 4 * np.median(per))]


def flags(vol, found, res, agree):
    f = []
    if len(found["repeated"]):
        f.append(f"Slices {runs(found['repeated'])} repeat the slice before them. They were left out of the fit and moved with their original.")
    if len(found["blank"]):
        f.append(f"Slices {runs(found['blank'])} are blank. Their motion was interpolated.")
    if len(found["soft"]):
        f.append(f"Slices {runs(found['soft'])} are less sharp than their neighbors.")
    if not all(vol.voxel_nm):
        f.append("The source does not give the full voxel size. Use --voxel to set it.")
    t = found["thickness_nm"]
    if t and found["noise"] > 0.05:
        f.append(f"Neighboring slices share noise (correlation {found['noise']:.2f}), so the source was interpolated along Z before. "
                 f"That fits original slices about {t:g} nm thick. Unprocessed frames would give a better result.")
    weak = disagree(res, agree)
    if len(weak):
        f.append(f"The two halves of the frames disagree by more than usual at slices {runs(weak)}. Check these by eye.")
    big = np.abs(res.correction).max(1)
    if big.max() > 10 and res.face is None:                 # around a cut face the edge of the frame is no part of the volume
        f.append(f"Corrections above 10 px at slices {runs(np.flatnonzero(big > 10))}. The edge of the frame is empty there.")
    return f


def write(path, vol, found, res, scores, agree, flagged, views, files, seconds, trend):
    lines = res.motion.shifts(res.correction, res.motion.at)
    x, y = lines[:, 0, 0], lines[..., 1].mean(1)
    curve = np.ptp(lines[..., 1], axis=1)
    k = min(scores)
    s = scores[k]
    tile = lambda v, t: f'<div class="card tile"><b>{v}</b><span class="dim">{t}</span></div>'
    o = [f"<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>{html.escape(vol.name)}: alignment report</title><style>{CSS}</style><main>"]
    vx = " x ".join(f"{v:.4g}" if v else "?" for v in vol.voxel_nm)
    o.append(f"<h1>{html.escape(vol.name)}</h1><p class=dim>{vol.shape[2]} x {vol.shape[1]} x {vol.shape[0]} voxels of {vx} nm. {html.escape(vol.source)}. Aligned in {seconds / 60:.0f} min.</p>")
    o.append('<div class="tiles">' + tile(f"{s['source']['frame_y']:.2f} to {s['lines']['frame_y']:.2f} px", "Y jitter between slices, before and after")
             + tile(f"{s['source']['frame_x']:.2f} to {s['lines']['frame_x']:.2f} px", "X jitter between slices, before and after")
             + tile(f"{int((curve > 1).sum())}", "slices that moved by more than 1 px while being scanned")
             + tile(f"{np.abs(lines).max():.1f} px", "largest correction") + "</div>")
    if flagged:
        o.append("<h2>To check</h2><div class=card><ul>" + "".join(f"<li>{html.escape(f)}</li>" for f in flagged) + "</ul></div>")
    o.append("<h2>Accuracy on data left out of the fit</h2><p>Motion was found from one half of each frame and judged on the other half. The halves share scan lines but no tissue. "
             "Only motion faster than about 6 slices is judged.</p><div class='card scroll'><table><tr><th>Slices apart</th><th>Correction</th><th>Y jitter, px RMS</th><th>X jitter, px RMS</th><th>Line bands off by more than 1 px</th></tr>")
    for k, m in scores.items():
        for key, name in (("source", "None (source)"), ("frames", "Whole-frame shifts"), ("lines", "Shifts and scan-line motion")):
            o.append(f"<tr><td>{k}</td><td>{name}</td><td>{m[key]['frame_y']:.3f}</td><td>{m[key]['frame_x']:.3f}</td><td>{m[key]['bands_off']:.1f} %</td></tr>")
    o.append(f"</table></div><p class=dim>The halves agree on the fast Y motion with correlation {agree['frame_corr_y']:.2f}, and on the line curves with {agree['line_corr']:.2f}. "
             f"Their difference suggests an error of about {agree['error_x']:.2f} px in X and {agree['error_y']:.2f} px in Y. "
             "Line bands compared over more slices differ mostly because the tissue does.</p>")
    o.append("<h2>Most affected places, YZ view</h2>")
    for z0, z1, i, y0, y1 in views.pick(np.abs(y) + curve):
        a, b = (views.gray(v[1][z0:z1, y0:y1, i]) for v in (views.before, views.after))
        o.append(_pair(a, b, f"Slices {z0} to {z1 - 1} (down), lines {y0} to {y1 - 1} (across), x = {views.xs[i]}"))
    o.append("<h2>Whole volume</h2>")
    o.append(_pair(views.gray(views.before[0][:, 1]), views.gray(views.after[0][:, 1]), f"XZ view at line {views.ys[1]}"))
    o.append(_pair(views.gray(views.before[1][:, :, 1]), views.gray(views.after[1][:, :, 1]), f"YZ view at x = {views.xs[1]}"))
    o.append("<h2>Correction applied</h2><p>Use the pointer or the arrow keys to read values. All values are in <code>motion.csv</code>.</p>")
    o.append(_plot([("X", "x", x), ("Y, mean of the frame", "y", y)], "Shift in px against slice"))
    o.append('<div style="height:12px"></div>' + _plot([("Y motion within the frame", "y", curve)], "Range in px against slice"))
    low = res.motion.shifts(res.trend, res.motion.at).mean(1)
    low = low - low[0]
    o.append(f"<h2>{'Solved path, straightened completely' if trend == 'remove' else 'Left as it is in the source'}</h2><p>Slices can only be compared with each other, so slow drift looks the same as tissue that leans. "
             "Motion is corrected only as far as both halves of the frames show it; the rest, drawn here, is kept. "
             f"The two halves of the frames disagree about this path by up to {max(agree['slow_disagreement_x'], agree['slow_disagreement_y']):.0f} px, "
             "which shows how far it depends on the tissue. Fiducial marks or stage positions would be needed to tell them apart.</p>")
    o.append(_plot([("X", "x", low[:, 0]), ("Y", "y", low[:, 1])], "Path in px against slice"))
    o.append("<h2>Files</h2><div class=card><ul>" + "".join(f"<li>{html.escape(f)}</li>" for f in files) + "</ul><p class=dim>Pixel value 0 means not imaged. The source file was not changed.</p></div>")
    o.append(f"</main><script>{JS}</script></html>")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("".join(o))
