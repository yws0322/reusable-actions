"""Overview video for the project page, in the page's own style (strawberry-matcha palette, Inter Tight).

Scenes: title -> problem -> idea (Fig. 1 A, animated) -> method (Fig. 1 B, animated) -> four real-robot comparisons ->
two LIBERO comparisons -> results chart -> UMAP analysis -> end card. Each scene is rendered to its own clip (Pillow
frames, or ffmpeg compositing over the comparison clips made by make_real_videos.py / make_sim_videos.py), then the
clips are joined with short cross-fades.

Figure animation: nothing is drawn on the figure. Elements of the figure itself (frames, adapter blocks, bars, output
squares) are found by colour in static/images/mainfig.png and animated in place: they pulse, pop in, or grow.
Layout: every scene uses the same grid (header at a fixed top margin, media centred in the space left, one caption line
below the media), and text is wrapped into lines of balanced width.
Run: python tools/make_overview_video.py   (from project_page/, needs ffmpeg) -> static/videos/teaser.mp4
"""
import json, subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
FONTS = ROOT / 'tools/fonts'
WORK = ROOT / 'tools/_overview_build'
OUT = ROOT / 'static/videos/teaser.mp4'
W, H, FPS = 1920, 1080, 30
XF = 0.45  # cross-fade seconds

INK, INK2, MUTED = (17, 17, 17), (60, 60, 67), (120, 120, 126)
PINK, PINK2, PINK3, CREAM = (240, 108, 120), (248, 146, 156), (249, 195, 203), (245, 231, 184)
GREEN, GREEN2 = (100, 138, 66), (131, 154, 90)
PINK_INK = (194, 74, 88)

def font(name, size): return ImageFont.truetype(str(FONTS / f'{name}.ttf'), size)
F = {
    'title': font('InterTight-Bold', 80), 'author': font('InterTight-Medium', 33), 'sub': font('InterTight-Regular', 30),
    'stmt': font('InterTight-SemiBold', 54), 'stmt_b': font('InterTight-Bold', 54),
    'mhead': font('InterTight-Bold', 52),
    'label': font('InterTight-SemiBold', 24),
    'expl': font('InterTight-Medium', 36), 'expl_b': font('InterTight-Bold', 36),
    'cap': font('InterTight-Medium', 35), 'cap_b': font('InterTight-Bold', 35),
    'chip': font('InterTight-SemiBold', 24),
    'num': font('InterTight-Bold', 30), 'axis': font('InterTight-SemiBold', 27), 'axis2': font('InterTight-Medium', 23),
}
TOP = 78          # label top margin on media scenes
GAP_K = 28        # label pill -> headline
GAP_E = 20        # headline -> explanation
GAP_MEDIA = 42    # header -> media
GAP_CAP = 28      # media -> caption
BOTTOM = 62       # caption bottom margin

# ---------------------------------------------------------------- text helpers
def tw(s, f): return f.getlength(s)

def balanced_lines(text, f, maxw):
    """Fewest lines that fit maxw, with the break points chosen so the lines are as even as possible."""
    words = text.split()
    n = len(words)
    def width(i, j): return tw(' '.join(words[i:j]), f)
    for k in range(1, n + 1):
        INF = float('inf')
        best = [[INF] * (n + 1) for _ in range(k + 1)]; prev = [[0] * (n + 1) for _ in range(k + 1)]
        best[0][0] = 0
        for lines in range(1, k + 1):
            for j in range(1, n + 1):
                for i in range(lines - 1, j):
                    wdt = width(i, j)
                    if wdt > maxw or best[lines - 1][i] == INF: continue
                    cost = max(best[lines - 1][i], wdt)
                    if cost < best[lines][j]: best[lines][j] = cost; prev[lines][j] = i
        if best[k][n] < INF:
            out, j = [], n
            for lines in range(k, 0, -1):
                i = prev[lines][j]; out.append(' '.join(words[i:j])); j = i
            return out[::-1]
    return [text]

def line_h(f, lead=1.18):
    a, d = f.getmetrics(); return int((a + d) * lead)

def block_h(text, f, maxw, lead=1.18):
    return len(balanced_lines(text, f, maxw)) * line_h(f, lead)

def draw_block(d, cx, y, text, f, fill, maxw, lead=1.18):
    lh = line_h(f, lead)
    for i, line in enumerate(balanced_lines(text, f, maxw)):
        d.text((cx, y + i * lh), line, font=f, fill=fill, anchor='ma')
    return y + block_h(text, f, maxw, lead)

def draw_kicker(d, cx, y, s, color=PINK_INK, spacing=4):
    s = s.upper(); f = F['kick']
    total = sum(f.getlength(ch) for ch in s) + spacing * (len(s) - 1)
    x = cx - total / 2
    for ch in s:
        d.text((x, y), ch, font=f, fill=color, anchor='la'); x += f.getlength(ch) + spacing
    return y + line_h(f, 1.0)

def draw_label(d, cx, y, s):
    """Small section label: text inside a soft pink pill."""
    f = F['label']; w = f.getlength(s); asc, desc = f.getmetrics()
    px, py = 18, 7
    h = asc + desc + 2 * py
    d.rounded_rectangle([cx - w / 2 - px, y, cx + w / 2 + px, y + h], h / 2, fill=(253, 236, 239))
    d.text((cx, y + py), s, font=f, fill=PINK_INK, anchor='ma')
    return y + h

def parse_rich(text):
    """'plain **highlighted words**, plain' -> [(word, n)] where the first n characters of word are highlighted
    (so punctuation right after a closing marker stays plain)."""
    out, on = [], False
    for w in text.split():
        if w.startswith('**'): on = True; w = w[2:]
        k = w.rfind('**')
        if k >= 0:
            w = w[:k] + w[k + 2:]; out.append((w, k)); on = False
        else:
            out.append((w, len(w) if on else 0))
    return out

def draw_rich(im, cx, y, text, f, maxw, lead=1.08, color=INK, mode='grad', fb=None):
    """Centred, balanced lines; highlighted text gets a pink-to-green gradient (mode='grad') or a bolder ink (mode='bold').
    A newline in text forces a line break; each part is balanced on its own."""
    if '\n' in text:
        for part in text.split('\n'):
            y = draw_rich(im, cx, y, part.strip(), f, maxw, lead, color, mode, fb)
        return y
    words = parse_rich(text); fb = fb or f
    lines = balanced_lines(' '.join(w for w, _ in words), fb, maxw)
    lh = line_h(f, lead); d = ImageDraw.Draw(im); k = 0; sp = f.getlength(' ')
    for li, line in enumerate(lines):
        n = len(line.split()); seg = words[k:k + n]; k += n
        parts = [(w[:h], w[h:]) for w, h in seg]          # (highlighted head, plain tail)
        widths = [fb.getlength(a) + f.getlength(b) for a, b in parts]
        x = cx - (sum(widths) + sp * (len(seg) - 1)) / 2; yy = y + li * lh
        runs, cur = [], None
        for (a, b), wd in zip(parts, widths):
            if a:
                if mode == 'grad':
                    if cur is None: cur = [x, x, []]
                    cur[1] = x + fb.getlength(a); cur[2].append((x, a))
                else:
                    d.text((x, yy), a, font=fb, fill=INK, anchor='la')
            if b:
                d.text((x + fb.getlength(a), yy), b, font=f, fill=color, anchor='la')
            if b or not a:
                if cur is not None: runs.append(cur); cur = None
            x += wd + sp
        if cur is not None: runs.append(cur)
        for x0, x1, items in runs:       # gradient fill through a text mask
            m = Image.new('L', im.size, 0); dm = ImageDraw.Draw(m)
            for xx, w in items: dm.text((xx, yy), w, font=fb, fill=255, anchor='la')
            gw = max(int(x1 - x0), 1)
            ramp = np.linspace(0, 1, gw)[None, :, None]
            g = (np.array(PINK) * (1 - ramp) + np.array(GREEN) * ramp).astype(np.uint8)
            grad = Image.new('RGB', im.size, PINK); grad.paste(Image.fromarray(np.repeat(g, im.size[1], 0)), (int(x0), 0))
            im.paste(grad, (0, 0), m)
    return y + len(lines) * lh

def rich_h(text, f, maxw, lead=1.08, fb=None):
    if '\n' in text: return sum(rich_h(p.strip(), f, maxw, lead, fb) for p in text.split('\n'))
    return len(balanced_lines(' '.join(w for w, _ in parse_rich(text)), fb or f, maxw)) * line_h(f, lead)

def header(im, kick, head, expl=None, maxw=1500, top=TOP):
    """Label, headline and an optional one-line explanation from y=top; returns where the media area starts."""
    d = ImageDraw.Draw(im)
    y = draw_label(d, W / 2, top, kick) + GAP_K if kick else top
    y = draw_block(d, W / 2, y, head, F['mhead'], INK, maxw, 1.04)
    if expl:
        y = draw_rich(im, W / 2, y + GAP_E, expl, F['expl'], 1760, 1.2, color=INK2, mode='bold', fb=F['expl_b'])
    return y + GAP_MEDIA

def header_h(kick, head, expl=None, maxw=1500, top=TOP):
    probe = Image.new('RGB', (W, H)); return header(probe, kick, head, expl, maxw, top)

def stack_layout(kick, head, expl, aspect, maxw=1600, caption=True, shrink=1.0):
    """Header, then the caption right under it, then the media; the whole block is centred vertically.
    Returns (top, caption_y, (x, y, w, h))."""
    hh = header_h(kick, head, expl, top=0) - GAP_MEDIA
    cap = (16 + line_h(F['cap'], 1.2)) if caption else 0
    w = min(maxw, (H - 2 * BOTTOM - hh - cap - GAP_MEDIA) / aspect) * shrink; h = w * aspect
    top = int((H - (hh + cap + GAP_MEDIA + h)) / 2)
    return top, top + hh + 16, (int((W - w) / 2), int(top + hh + cap + GAP_MEDIA), int(w), int(h))

def media_box(top_y, aspect, caption=True, maxw=1600):
    """Largest box of the given height/width aspect that fits between top_y and the caption line, centred."""
    bottom = H - BOTTOM - (line_h(F['cap'], 1.0) + GAP_CAP if caption else 0)
    h_avail = bottom - top_y
    w = min(maxw, h_avail / aspect); h = w * aspect
    return int((W - w) / 2), int(top_y + (h_avail - h) / 2), int(w), int(h)

# ---------------------------------------------------------------- drawing helpers
def background():
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.ones((H, W, 3), np.float32) * 255
    def blob(cx, cy, rx, ry, color, a):
        dd = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
        w = np.clip(1 - dd, 0, 1) ** 1.6 * a
        img[:] = img * (1 - w[..., None]) + np.array(color, np.float32) * w[..., None]
    blob(0.10 * W, -0.05 * H, 0.62 * W, 0.80 * H, PINK3, 0.55)
    blob(0.95 * W, 0.02 * H, 0.50 * W, 0.70 * H, CREAM, 0.60)
    blob(0.55 * W, 1.08 * H, 0.55 * W, 0.60 * H, GREEN2, 0.22)
    return Image.fromarray(img.clip(0, 255).astype(np.uint8))

BG = None

def background_at(t, scale=4):
    """The page gradient with its three blobs drifting slowly (computed at 1/scale resolution, then upscaled)."""
    w, h = W // scale, H // scale
    y, x = np.mgrid[0:h, 0:w].astype(np.float32); x *= scale; y *= scale
    img = np.ones((h, w, 3), np.float32) * 255
    def blob(cx, cy, rx, ry, color, a):
        dd = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2
        wgt = np.clip(1 - dd, 0, 1) ** 1.6 * a
        img[:] = img * (1 - wgt[..., None]) + np.array(color, np.float32) * wgt[..., None]
    tau = 2 * np.pi
    blob((0.10 + 0.05 * np.sin(tau * t / 7)) * W, (-0.05 + 0.06 * np.cos(tau * t / 9)) * H, 0.62 * W, 0.80 * H, PINK3, 0.55)
    blob((0.95 + 0.05 * np.sin(tau * t / 8 + 1)) * W, (0.02 + 0.06 * np.sin(tau * t / 6 + 2)) * H, 0.50 * W, 0.70 * H, CREAM, 0.60)
    blob((0.55 + 0.08 * np.sin(tau * t / 10 + 3)) * W, (1.08 + 0.04 * np.cos(tau * t / 7)) * H, 0.55 * W, 0.60 * H, GREEN2, 0.22)
    return Image.fromarray(img.clip(0, 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
WHITE = Image.new('RGB', (W, H), 'white')  # scenes with a figure or video use a plain white background

def ease(t): t = min(max(t, 0), 1); return 1 - (1 - t) ** 3

def fade_layer(im, lay, a):
    lay.putalpha(lay.getchannel('A').point(lambda v: int(v * a)))
    im.alpha_composite(lay)

def encode(frames, path, n):
    p = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
                          '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', str(path)],
                         stdin=subprocess.PIPE)
    for i in range(n):
        p.stdin.write(np.asarray(frames(i / FPS).convert('RGB')).tobytes())
    p.stdin.close(); p.wait()

def icon(d, cx, cy, ok, r=13):
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=GREEN if ok else PINK)
    c = (255, 255, 255)
    if ok: d.line([(cx - 5.5, cy + 0.5), (cx - 1.8, cy + 4.2), (cx + 6, cy - 4.5)], fill=c, width=3, joint='curve')
    else:
        d.line([(cx - 4.5, cy - 4.5), (cx + 4.5, cy + 4.5)], fill=c, width=3)
        d.line([(cx + 4.5, cy - 4.5), (cx - 4.5, cy + 4.5)], fill=c, width=3)

def chip(d, x, y, label, ok):
    w = tw(label, F['chip'])
    d.rounded_rectangle([x, y, x + w + 64, y + 42], 21, fill=(255, 255, 255, 240))
    icon(d, x + 23, y + 21, ok)
    d.text((x + 45, y + 21), label, font=F['chip'], fill=INK, anchor='lm')

# ---------------------------------------------------------------- figure animation (nothing drawn on top of the figure)
FIG = np.asarray(Image.open(ROOT / 'static/images/mainfig.png').convert('RGB')).copy()
# erase the (A) and (B) panel labels (dark glyphs in the two top-left corners)
for x0, x1 in [(0, 110), (1290, 1400)]:
    FIG[0:72, x0:x1] = 255   # the corners hold only the label glyphs
FIGI = Image.fromarray(FIG)
A_BOX = (0, 0, 1250, 836)
B_BOX = (1300, 40, 2736, 836)

def ring_color(box, near=5, far=10):
    """Background colour around an element: the lighter half of a ring a few pixels outside its box."""
    x0, y0, x1, y1 = box
    ring = np.concatenate([FIG[y0 - far:y0 - near, x0:x1].reshape(-1, 3), FIG[y1 + near:y1 + far, x0:x1].reshape(-1, 3),
                           FIG[y0:y1, x0 - far:x0 - near].reshape(-1, 3), FIG[y0:y1, x1 + near:x1 + far].reshape(-1, 3)])
    light = ring[ring.sum(1) >= np.median(ring.sum(1))]
    return tuple(int(v) for v in np.median(light, 0))

import cv2

def line_mask(region, thr=14, ksize=21, drop_vertical=False, min_bright=0, drop_horizontal=False, exclude=()):
    """Pixels of thin lines inside region: they differ from a median-filtered background estimate."""
    x0, y0, x1, y1 = region; pad = ksize
    sub = FIG[y0 - pad:y1 + pad, x0 - pad:x1 + pad]
    bg = np.stack([cv2.medianBlur(np.ascontiguousarray(sub[..., c]), ksize) for c in range(3)], -1).astype(int)
    m = (np.abs(sub.astype(int) - bg).max(-1) > thr)[pad:-pad, pad:-pad]
    if drop_vertical:   # remove straight vertical outlines that cross the region
        v = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((25, 1), np.uint8))
        m &= ~cv2.dilate(v, np.ones((1, 3), np.uint8)).astype(bool)
    if drop_horizontal:  # remove straight horizontal outlines (box borders) crossing vertical-arrow regions
        hz = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, 25), np.uint8))
        m &= ~cv2.dilate(hz, np.ones((3, 1), np.uint8)).astype(bool)
    if min_bright: m &= FIG[y0:y1, x0:x1].max(-1) >= min_bright
    for ex0, ey0, ex1, ey1 in exclude:   # text inside the region stays untouched
        m[max(ey0 - y0, 0):max(ey1 - y0, 0), max(ex0 - x0, 0):max(ex1 - x0, 0)] = False
    lab, n = ndimage.label(m, structure=np.ones((3, 3)))
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    m = np.isin(lab, [k + 1 for k, sz in enumerate(sizes) if sz >= 20])
    full = np.zeros(FIG.shape[:2], bool); full[y0:y1, x0:x1] = m
    return full

def arrow_mask(region, exclude=(), drop=None):
    """Grey arrow pixels in panel B: the (119,119,119) core plus its anti-aliased edge, never the lighter box borders."""
    x0, y0, x1, y1 = region
    sub = FIG[y0:y1, x0:x1].astype(int)
    v, sat = sub.max(-1), sub.max(-1) - sub.min(-1)
    core = (np.abs(v - 119) < 16) & (sat < 10)
    ring = cv2.dilate(core.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    border_like = (np.abs(v - 181) < 9) & (sat < 8)
    m = ring & (sat < 12) & (v < 246) & ~border_like
    if drop == 'h':     # vertical arrows: remove long horizontal box borders
        hz = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, 31), np.uint8))
        m &= ~cv2.dilate(hz, np.ones((3, 1), np.uint8)).astype(bool)
    if drop == 'v':     # horizontal arrows: remove long vertical box borders
        vt = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((31, 1), np.uint8))
        m &= ~cv2.dilate(vt, np.ones((1, 3), np.uint8)).astype(bool)
    for ex0, ey0, ex1, ey1 in exclude:
        m[max(ey0 - y0, 0):max(ey1 - y0, 0), max(ex0 - x0, 0):max(ex1 - x0, 0)] = False
    full = np.zeros(FIG.shape[:2], bool); full[y0:y1, x0:x1] = m
    return full

def repair_borders(img, mask, reach=9):
    """Where an erased arrow crossed a straight box border, continue the border through the gap: a masked pixel gets
    the border colour when the unmasked pixels a few px to both sides (or above and below) share a non-background colour."""
    out = img.copy(); ys, xs = np.nonzero(mask)
    Hh, Ww = mask.shape
    for y, x in zip(ys, xs):
        for dy, dx in ((0, 1), (1, 0)):
            ca = cb = None
            for k in range(2, reach):
                ya, xa, yb, xb = y - dy * k, x - dx * k, y + dy * k, x + dx * k
                if ca is None and 0 <= ya < Hh and 0 <= xa < Ww and not mask[ya, xa]: ca = FIG[ya, xa].astype(int)
                if cb is None and 0 <= yb < Hh and 0 <= xb < Ww and not mask[yb, xb]: cb = FIG[yb, xb].astype(int)
            if ca is not None and cb is not None and np.abs(ca - cb).max() < 14 and ca.min() < 235:
                # both sides are the same non-white colour: part of a border line running through this pixel
                out[y, x] = ((ca + cb) // 2).astype(np.uint8); break
    return out

class Anim:
    """Animates one crop of the figure. elems: (box, kind, t0, dur[, amp]) with kind pulse | pop | grow.
    draws: (mask, (dx, dy), t0, dur) line groups that are erased first and then drawn along (dx, dy)."""
    def __init__(self, crop, width, elems, draws=(), glow_color=PINK, glow_halo=0.0, glow_width=0.16):
        self.crop, self.s = crop, width / (crop[2] - crop[0])
        self.size = (int(width), int((crop[3] - crop[1]) * self.s))
        orig = FIGI.crop(crop).resize(self.size, Image.LANCZOS)
        self.items = []
        for e in elems:
            box, kind, t0, dur = e[:4]; amp = e[4] if len(e) > 4 else 0.16
            b = self.to_local(box)
            src = FIGI_NOBARS if kind == 'fade' else FIGI
            patch = src.crop(box).resize((max(1, b[2] - b[0]), max(1, b[3] - b[1])), Image.LANCZOS)
            self.items.append(dict(b=b, kind=kind, t0=t0, dur=dur, amp=amp, patch=patch, bg=ring_color(box)))
        self.base = orig
        self.glows = []
        yy, xx = np.mgrid[0:self.size[1], 0:self.size[0]].astype(np.float32)
        for mk, (dx, dy), t0, dur in draws:
            m = mk[crop[1]:crop[3], crop[0]:crop[2]].astype(np.uint8) * 255
            core = np.asarray(Image.fromarray(m).resize(self.size, Image.BILINEAR)).astype(np.float32) / 255
            halo = np.asarray(Image.fromarray((core * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(4))).astype(np.float32) / 255
            halo = np.clip(halo * 2.2, 0, 1)
            ph = xx * dx + yy * dy; on = core > 0.05
            lo, hi = ph[on].min(), ph[on].max()
            self.glows.append(dict(core=core, halo=halo, ph=(ph - lo) / max(hi - lo, 1), t0=t0, dur=dur))
        self.glow_color = np.array(glow_color, np.float32); self.glow_halo = glow_halo; self.glow_width = glow_width
    def to_local(self, box):
        x0, y0, x1, y1 = box
        return (int((x0 - self.crop[0]) * self.s), int((y0 - self.crop[1]) * self.s),
                int(round((x1 - self.crop[0]) * self.s)), int(round((y1 - self.crop[1]) * self.s)))
    def frame(self, t):
        im = self.base.copy()
        if self.glows:
            alpha = np.zeros(self.size[::-1], np.float32)
            for g in self.glows:
                # a short band of light runs along the line once (in the order the method runs); the rest stays as drawn
                p = (t - g['t0']) / g['dur']
                if p <= 0 or p > 1.4: continue
                front = p * 1.25                           # band centre moves past the end of the line
                band = np.clip(1 - np.abs(g['ph'] - front + 0.1) / self.glow_width, 0, 1) ** 1.3
                alpha = np.maximum(alpha, (0.95 * g['core'] + self.glow_halo * g['halo']) * band)
            if alpha.max() > 0:
                b_ = np.asarray(im).astype(np.float32)
                im = Image.fromarray((b_ * (1 - alpha[..., None]) + self.glow_color * alpha[..., None]).clip(0, 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        tops = []
        for it in self.items:
            x0, y0, x1, y1 = it['b']; p = (t - it['t0']) / it['dur']
            if it['kind'] == 'fade' and p < 1:
                d.rectangle([x0, y0, x1, y1], fill=it['bg'])
                if p > 0: im.paste(it['patch'], (x0, y0), Image.new('L', it['patch'].size, int(255 * ease(p))))
                continue
            if it['kind'] in ('pop', 'grow') and p < 1:
                d.rectangle([x0 - 3, y0 - 3, x1 + 3, y1 + 3], fill=it['bg'])
                if p <= 0: continue
                if it['kind'] == 'grow':
                    h = int((y1 - y0) * ease(p))
                    if h > 0: im.paste(it['patch'].crop((0, y1 - y0 - h, x1 - x0, y1 - y0)), (x0, y1 - h))
                else:
                    tops.append((it, 0.6 + 0.4 * ease(p), ease(p)))
            elif it['kind'] == 'pulse' and 0 <= p <= 1:
                tops.append((it, 1 + it['amp'] * np.sin(np.pi * p), 1.0))
        for it, sc, a in tops:
            x0, y0, x1, y1 = it['b']
            w, h = max(1, int((x1 - x0) * sc)), max(1, int((y1 - y0) * sc))
            patch = it['patch'].resize((w, h), Image.LANCZOS)
            if it['kind'] == 'pulse': patch = ImageEnhance.Brightness(patch).enhance(1.06)
            mask = Image.new('L', (w, h), int(255 * a))
            im.paste(patch, (int((x0 + x1 - w) / 2), int((y0 + y1 - h) / 2)), mask)
        return im

from scipy import ndimage

def slow(el, draws, k):
    """Stretch every start time and duration by k."""
    return ([(e[0], e[1], e[2] * k, e[3] * k, *e[4:]) for e in el], [(m, d, t0 * k, dur * k) for m, d, t0, dur in draws])

# panel A: demonstration frames (3 columns x 4 rows) and the five frames of the new task
DEMO_X = [(31, 183), (222, 375), (414, 567)]
DEMO_Y = [(154, 261), (292, 400), (432, 540), (571, 678)]
NEW = [((1014, 71, 1167, 178), [(0, 1), (1, 1), (2, 1)]),          # pink  <- pink demo frames
       ((1014, 210, 1167, 317), [(2, 2)]),                           # green <- "turn on the stove" frame
       ((1014, 349, 1167, 456), [(0, 1), (1, 1), (2, 1)]),          # pink
       ((1014, 489, 1167, 595), [(0, 2), (1, 2)]),                   # cyan
       ((1014, 628, 1167, 734), [(0, 3), (1, 3), (2, 3)])]          # teal

def anim_A(width, k=1.0):
    """Green path only: the green demonstration frame pulses, its lines are drawn into the VLA, the five lines into and
    out of the router are drawn, the router pulses, and the green frame of the new task pops in."""
    green_demo = (DEMO_X[2][0], DEMO_Y[2][0], DEMO_X[2][1], DEMO_Y[2][1])
    green_new = NEW[1][0]
    router = (810, 262, 935, 585)
    draws = [(line_mask((562, 335, 738, 487), thr=18, drop_vertical=True, min_bright=110, exclude=[(640, 398, 714, 442)]), (1, 0), 0.9, 0.9),
             (line_mask((757, 285, 813, 555), thr=18, drop_vertical=True), (1, 0), 1.85, 0.4),
             (line_mask((934, 245, 1014, 545), thr=18, drop_vertical=True), (1, 0), 2.55, 0.6)]
    el = [(green_demo, 'pulse', 0.35, 0.6), (router, 'pulse', 2.2, 0.5, 0.04),
          (green_new, 'pulse', 3.1, 0.6, 0.12)]
    el, draws = slow(el, draws, k)
    return Anim(A_BOX, width, el, draws, glow_color=(118, 186, 58), glow_halo=0.5, glow_width=0.22)

# panel B: adapters in (1), w* bars, composed-action squares and adapters in (2), router output bars
ADAPT1 = [(1860, 313, 1894, 380), (1910, 313, 1944, 380), (1961, 314, 1994, 380), (2011, 314, 2044, 380), (2060, 313, 2094, 380)]
WSTAR = [(2210, 351, 2223, 386), (2252, 305, 2265, 386)]
COMPOSED = [(2372, 192, 2423, 243), (2439, 192, 2490, 243), (2506, 192, 2557, 243), (2572, 192, 2623, 243), (2639, 192, 2690, 243)]
ADAPT2 = [(2414, 317, 2448, 384), (2464, 317, 2498, 384), (2515, 318, 2548, 384), (2565, 318, 2598, 384), (2615, 317, 2648, 384)]
ROUTER_W = [(2210, 671, 2223, 715), (2231, 688, 2244, 715), (2252, 655, 2265, 715), (2273, 705, 2285, 715)]
WSTAR_CHART = (2178, 295, 2296, 428)    # w* bars + baseline + label
W_CHART = (2183, 650, 2296, 760)        # w bars + baseline + label
_nb = FIG.copy()
for bx in WSTAR + ROUTER_W:
    _nb[bx[1] - 3:bx[3] + 1, bx[0] - 3:bx[2] + 3] = ring_color(bx)
FIGI_NOBARS = Image.fromarray(_nb)

def anim_B(width, k=1.0):
    """In the order the method runs: inputs -> adapters -> per-adapter outputs -> OMP -> w* -> composed policy
    -> composed action, then pooling -> router -> w, and finally L_route tying w to w*."""
    V = lambda r, **k: arrow_mask(r, drop='h', **k)     # vertical arrows
    Hz = lambda r, **k: arrow_mask(r, drop='v', **k)    # horizontal arrows
    UP, DOWN, RIGHT = (0, -1), (0, 1), (1, 0)
    LR_LABEL = (2200, 505, 2275, 548)
    draws = [(V((1310, 500, 2145, 560)), UP, 0.3, 0.6),           # input tokens -> VLM and action expert
             (V((1855, 225, 2105, 312)), UP, 1.45, 0.5),          # adapters -> their outputs
             (arrow_mask((2170, 180, 2256, 296)), DOWN, 2.35, 0.5),  # OMP
             (Hz((2292, 330, 2414, 360)), RIGHT, 3.45, 0.45),     # w* -> composed policy
             (V((2380, 500, 2680, 560)), UP, 3.55, 0.45),         # input tokens -> action expert (2)
             (V((2380, 225, 2680, 282)), UP, 4.45, 0.4),          # composed adapters -> composed action
             (V((1536, 610, 1566, 712)), DOWN, 6.45, 0.4),        # pooling drop
             (Hz((1546, 688, 1645, 719)), RIGHT, 6.8, 0.3),       # -> pooled embedding
             (Hz((1724, 688, 1805, 719)), RIGHT, 7.3, 0.3),       # -> router
             (Hz((2100, 688, 2182, 719)), RIGHT, 7.85, 0.3),      # router -> w
             (V((2218, 440, 2260, 604), exclude=[LR_LABEL]), UP, 8.9, 0.5)]   # L_route arrow
    el = []
    for i, b in enumerate(ADAPT1): el.append((b, 'pulse', 0.95 + 0.08 * i, 0.5, 0.12))
    el.append(((1790, 136, 2144, 244), 'pulse', 1.9, 0.6, 0.05))   # stacked per-adapter outputs
    el.append((WSTAR_CHART, 'pulse', 2.8, 0.6, 0.12))               # w* lights up after OMP
    for i, b in enumerate(ADAPT2): el.append((b, 'pulse', 3.95 + 0.08 * i, 0.5, 0.12))
    for i, b in enumerate(COMPOSED): el.append((b, 'pulse', 4.8 + 0.08 * i, 0.5, 0.14))
    el.append(((1660, 678, 1712, 731), 'pulse', 7.05, 0.5, 0.16))  # pooled embedding
    el.append(((1817, 667, 2091, 741), 'pulse', 7.6, 0.5, 0.04))   # router
    el.append((W_CHART, 'pulse', 8.15, 0.6, 0.12))                  # w lights up after the router
    el.append((LR_LABEL, 'pulse', 9.05, 0.6, 0.14))                 # L_route label lights up with its arrow
    el, draws = slow(el, draws, k)
    return Anim(B_BOX, width, el, draws, glow_color=PINK, glow_halo=0.5, glow_width=0.22)

# ---------------------------------------------------------------- scenes
AUTHORS = 'Yeonwoo Seo*      Jeongsol Kim*      Yoojin Oh      Jong Chul Ye'
TITLE = 'Learning Reusable Actions from Demonstrations via Sparse Coding'

def title_layer(y0, lead=1.0):
    lay = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    lines = balanced_lines(TITLE, F['title'], 1500); lh = line_h(F['title'], lead); y = y0
    for i, l in enumerate(lines): d.text((W / 2, y + i * lh), l, font=F['title'], fill=INK, anchor='ma')
    y += len(lines) * lh + 34
    d.text((W / 2, y), AUTHORS, font=F['author'], fill=INK2, anchor='ma')
    y += line_h(F['author'], 1.0) + 22
    d.text((W / 2, y), 'KAIST AI', font=F['sub'], fill=MUTED, anchor='ma')
    return lay, y + line_h(F['sub'], 1.0)

def scene_title_video(path, clips, dur=3.8, speedup=2.0):
    """Opening card: drifting gradient, title block on top, a row of real-robot Ours clips (right half of each comparison)."""
    _, text_bottom = title_layer(0)
    n = len(clips); gap = 26; tw_ = int((1560 - gap * (n - 1)) / n); th = int(tw_ * 360 / 480)
    y0 = int((H - (text_bottom + 64 + th)) / 2)
    txt, _ = title_layer(y0)
    ty = y0 + text_bottom + 64; tx0 = int((W - (n * tw_ + (n - 1) * gap)) / 2)
    corner = Image.new('L', (tw_, th), 0); ImageDraw.Draw(corner).rounded_rectangle([0, 0, tw_ - 1, th - 1], 18, fill=255)
    need = int(dur * FPS * speedup) + 2
    tiles = []
    for c in clips:   # read the Ours half of each comparison clip
        cap = cv2.VideoCapture(str(c)); fr = []
        while len(fr) < need:
            ok, f = cap.read()
            if not ok: break
            fr.append(Image.fromarray(cv2.cvtColor(f[:, 496:976], cv2.COLOR_BGR2RGB)).resize((tw_, th), Image.LANCZOS))
        cap.release(); tiles.append(fr)
    def frame(t):
        im = background_at(t).convert('RGBA')
        k_src = int(t * FPS * speedup)
        for k, fr in enumerate(tiles):
            im.paste(fr[min(k_src, len(fr) - 1)], (tx0 + k * (tw_ + gap), ty), corner)
        im.alpha_composite(txt)
        return im
    encode(frame, path, int(dur * FPS))

TITLE_RICH = 'Learning **Reusable Actions** from\nDemonstrations via Sparse Coding'

def ease_back(t, k=1.6):
    t = min(max(t, 0), 1) - 1; return 1 + (k + 1) * t ** 3 + k * t ** 2

def scene_title_clean(path, dur=3.8):
    """Opening card on white: five adapter bars in the figure palette grow and gently breathe, then the title, authors and
    affiliation fade up one after another."""
    f_t = font('InterTight-Bold', 86)
    th = rich_h(TITLE_RICH, f_t, 1700, 1.04, f_t)
    cols = [PINK, PINK2, PINK3, CREAM, GREEN]; hs = [0.62, 0.92, 0.48, 0.74, 1.0]
    bw, bg_, bh = 22, 12, 72
    block = bh + 52 + th + 40 + line_h(F['author'], 1.0) + 20 + line_h(F['sub'], 1.0)
    y0 = int((H - block) / 2); ty = y0 + bh + 52
    def layer(kind):
        lay = Image.new('RGBA', (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
        if kind == 'title': draw_rich(lay, W / 2, ty, TITLE_RICH, f_t, 1700, 1.04, color=INK, mode='grad', fb=f_t)
        if kind == 'authors': d.text((W / 2, ty + th + 40), AUTHORS, font=F['author'], fill=INK2, anchor='ma')
        if kind == 'affil': d.text((W / 2, ty + th + 40 + line_h(F['author'], 1.0) + 20), 'KAIST AI', font=F['sub'], fill=MUTED, anchor='ma')
        return lay
    layers = [(layer('title'), 0.35), (layer('authors'), 0.6), (layer('affil'), 0.75)]
    bx0 = W / 2 - (5 * bw + 4 * bg_) / 2; base = y0 + bh
    def frame(t):
        im = WHITE.copy().convert('RGBA'); d = ImageDraw.Draw(im)
        for i, (c, h) in enumerate(zip(cols, hs)):
            g = ease_back((t - 0.08 * i) / 0.55)
            breathe = 1 + 0.10 * np.sin(2 * np.pi * (t / 1.9 + 0.23 * i)) * ease((t - 0.8) / 0.6)
            hh = max(bh * h * g * breathe, 0)
            if hh < 2: continue
            x = bx0 + i * (bw + bg_)
            d.rounded_rectangle([x, base - hh, x + bw, base], min(bw / 2, hh / 2), fill=c)
        for lay, t0 in layers:
            a = ease((t - t0) / 0.7)
            if a <= 0: continue
            fade_layer(im, lay.transform(lay.size, Image.AFFINE, (1, 0, 0, 0, 1, -16 * (1 - a))), a)
        return im
    encode(frame, path, int(dur * FPS))

def scene_end(path, dur=4.2):
    _, bottom = title_layer(0); txt, _ = title_layer(int((H - bottom) / 2))
    def frame(t):
        im = background_at(t).convert('RGBA'); lay = txt.copy()
        fade_layer(im, lay, ease(t / 0.8)); return im
    encode(frame, path, int(dur * FPS))

def scene_statement(path, text, dur=5.6):
    """One sentence, centred, keywords in the strawberry-to-matcha gradient."""
    hgt = rich_h(text, F['stmt'], 1760, 1.12, F['stmt_b'])
    def frame(t):
        im = BG.copy().convert('RGBA')
        lay = Image.new('RGBA', im.size, (0, 0, 0, 0)); a = ease(t / 0.8)
        draw_rich(lay, W / 2, (H - hgt) / 2 + 14 * (1 - a), text, F['stmt'], 1760, 1.12, color=INK, mode='grad', fb=F['stmt_b'])
        fade_layer(im, lay, a); return im
    encode(frame, path, int(dur * FPS))

def caption_at(captions, t):
    """captions: [(t_start, text)] -> (current text, previous text, blend)."""
    idx = max(i for i, (t0, _) in enumerate(captions) if t >= t0 or i == 0)
    t0 = captions[idx][0]; prev = captions[idx - 1][1] if idx > 0 else None
    return captions[idx][1], prev, ease((t - t0) / 0.35) if idx > 0 else 1.0

def draw_caption(im, y, text, a=1.0):
    lay = Image.new('RGBA', im.size, (0, 0, 0, 0))
    draw_rich(lay, W / 2, y, text, F['cap'], 1760, 1.2, color=INK2, mode='bold', fb=F['cap_b'])
    fade_layer(im, lay, a)

def scene_figure(path, kick, head, expl, make_anim, aspect, dur, captions):
    top, cap_y, (x, y, w, h) = stack_layout(kick, head, expl, aspect, maxw=1400, shrink=0.86)
    anim = make_anim(w)
    def frame(t):
        im = WHITE.copy().convert('RGBA')
        header(im, kick, head, expl, top=top)
        im.paste(anim.frame(t), (x, y))
        cur, prev, b = caption_at(captions, t)
        if prev is not None and b < 1: draw_caption(im, cap_y, prev, 1 - b)
        draw_caption(im, cap_y, cur, b)
        return im
    encode(frame, path, int(dur * FPS))

def scene_clip(path, clip, kick, head, expl, maxw=1600):
    """Header, then a pre-rendered clip (here the adapter-usage clip from tools/make_adapter_video.py) played once."""
    cap = cv2.VideoCapture(str(clip)); cw, ch = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    top, _, (x, y, w, h) = stack_layout(kick, head, expl, ch / cw, maxw=maxw, caption=False)
    bg = WHITE.copy().convert('RGBA'); header(bg, kick, head, expl, top=top); bg = bg.convert('RGB')
    frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)).resize((w, h), Image.LANCZOS))
    cap.release()
    def frame(t):
        im = bg.copy(); im.paste(frames[min(int(t * FPS), len(frames) - 1)], (x, y)); return im
    encode(frame, path, len(frames))

def scene_compare(path, clip, speedup, kick, instr, expl, srline, speed_label, aspect):
    bg = WHITE.copy().convert('RGBA')
    top, cap_y, (vx, vy, vw, vh) = stack_layout(kick, instr, expl, aspect, caption=False)
    header(bg, kick, instr, expl, top=top)
    bg_path = WORK / (path.stem + '_bg.png'); bg.convert('RGB').save(bg_path)
    top_l = bg.copy()
    hole = Image.new('L', top_l.size, 255)
    lw = int(vw * 480 / 976); rx0 = int(vx + vw * 496 / 976)
    ImageDraw.Draw(hole).rounded_rectangle([vx, vy, vx + lw - 1, vy + vh - 1], 20, fill=0)
    ImageDraw.Draw(hole).rounded_rectangle([rx0, vy, vx + vw - 1, vy + vh - 1], 20, fill=0)
    top_l.putalpha(hole)
    dt = ImageDraw.Draw(top_l)
    chip(dt, vx + 16, vy + 16, 'π0.5-LoRA', False)
    chip(dt, rx0 + 16, vy + 16, 'Ours', True)
    sw = tw(speed_label, F['chip'])
    dt.rounded_rectangle([vx + vw - sw - 42, vy + vh - 56, vx + vw - 16, vy + vh - 16], 20, fill=(17, 17, 17, 150))
    dt.text((vx + vw - 29 - sw / 2, vy + vh - 36), speed_label, font=F['chip'], fill='white', anchor='mm')
    top_path = WORK / (path.stem + '_top.png'); top_l.save(top_path)
    dur = dur_of(clip) / speedup + 0.5
    fc = (f'[1:v]setpts=PTS/{speedup},scale={vw}:{vh}:flags=lanczos,tpad=stop_mode=clone:stop_duration=5[v];'
          f'[0:v][v]overlay={vx}:{vy}[b];[b][2:v]overlay=0:0,fps={FPS},format=yuv420p,trim=duration={dur:.2f}[o]')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-loop', '1', '-i', str(bg_path), '-i', str(clip), '-loop', '1', '-i', str(top_path),
                    '-filter_complex', fc, '-map', '[o]', '-an', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18',
                    '-t', f'{dur:.2f}', str(path)], check=True)

METHODS = [('π0.5', PINK3), ('π0.5-LoRA', PINK2), ('AtomicVLA', CREAM), ('Ours', GREEN)]

def scene_chart(path, dur=6.4):
    groups = [('LIBERO-OOD', 'average', [40.8, 54.2, 41.7, 66.7]),
              ('LIBERO-10', 'no adaptation', [16.0, 12.2, 11.6, 18.4]),
              ('Real robot', 'average', [None, 60.5, None, 75.5])]
    expl = 'Success rate (%) on tasks outside the training set. **π0.5-LoRA** has the same number of trainable parameters as ours.'
    def frame(t):
        im = WHITE.copy().convert("RGBA")
        top = header(im, 'Results', 'Higher success on unseen tasks', expl)
        d = ImageDraw.Draw(im)
        widths = [26 + 12 + tw(l, F['axis2']) for l, _ in METHODS]; gapl = 44
        x = W / 2 - (sum(widths) + gapl * (len(METHODS) - 1)) / 2
        for (l, c), wd in zip(METHODS, widths):
            d.rounded_rectangle([x, top - 8, x + 26, top + 18], 7, fill=c)
            d.text((x + 38, top + 5), l, font=F['axis2'], fill=INK2, anchor='lm'); x += wd + gapl
        base_y = H - BOTTOM - 96; top_y = top + 90
        gw = 520; gx0 = W / 2 - 1.5 * gw; bw, bgap = 76, 14
        for gi, (name, sub, vals) in enumerate(groups):
            cx = gx0 + gi * gw + gw / 2
            present = [(k, v) for k, v in enumerate(vals) if v is not None]
            total = len(present) * bw + (len(present) - 1) * bgap
            d.line([(cx - 190, base_y), (cx + 190, base_y)], fill=(225, 225, 228), width=2)
            for j, (k, v) in enumerate(present):
                a = ease((t - 0.3 - 0.18 * gi - 0.1 * j) / 1.0)
                hgt = (base_y - top_y) * (v / 80) * a
                x0 = cx - total / 2 + j * (bw + bgap); x1 = x0 + bw
                col = METHODS[k][1]
                if hgt > 2:
                    d.rounded_rectangle([x0, base_y - hgt, x1, base_y], min(18, hgt / 2), fill=col)
                    d.rectangle([x0, base_y - min(hgt, 10), x1, base_y], fill=col)
                if a > 0.05:
                    d.text(((x0 + x1) / 2, base_y - hgt - 10), f'{v * a:.1f}', font=F['num'], fill=INK if k == 3 else INK2, anchor='md')
            d.text((cx, base_y + 20), name, font=F['axis'], fill=INK, anchor='ma')
            d.text((cx, base_y + 58), sub, font=F['axis2'], fill=MUTED, anchor='ma')
        return im
    encode(frame, path, int(dur * FPS))

def scene_umap(path, dur=6.8):
    ua = Image.open(ROOT / 'static/images/umap_a.png').convert('RGB')
    ub = Image.open(ROOT / 'static/images/umap_b.png').convert('RGB')
    kick, head = 'Analysis', 'Adapters specialize without annotations'
    expl = 'Each point is how **one adapter** changes the action at **one frame** of the training demonstrations.'
    top = header_h(kick, head, expl)
    gap = 140
    avail_h = H - BOTTOM - line_h(F['cap'], 1.0) - GAP_CAP - top
    ph = int(min(avail_h, (1500 - gap) / 2 * ua.size[1] / ua.size[0])); pw = int(ph * ua.size[0] / ua.size[1])
    ua = ua.resize((pw, ph), Image.LANCZOS); ub = ub.resize((pw, ph), Image.LANCZOS)
    x0 = int((W - (2 * pw + gap)) / 2); y = int(top + (avail_h - ph) / 2)
    caps = ['Colored by adapter: **one cluster per adapter**', 'Colored by task: **each cluster mixes many tasks**']
    def frame(t):
        im = WHITE.copy().convert('RGBA')
        header(im, kick, head, expl)
        for k, img in enumerate([ua, ub]):
            a = ease((t - 0.2 - 1.4 * k) / 0.8)
            if a <= 0: continue
            lay = Image.new('RGBA', im.size, (0, 0, 0, 0))
            px = x0 + k * (pw + gap)
            lay.paste(img, (px, int(y + 14 * (1 - a))))
            draw_rich(lay, px + pw / 2, y + ph + GAP_CAP, caps[k], F['cap'], pw + 120, 1.2, color=INK2, mode='bold', fb=F['cap_b'])
            fade_layer(im, lay, a)
        return im
    encode(frame, path, int(dur * FPS))

# ---------------------------------------------------------------- build
def dur_of(p):
    return float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(p)],
                                capture_output=True, text=True).stdout)

def main():
    global BG
    WORK.mkdir(parents=True, exist_ok=True)
    BG = background()
    real = ROOT / 'static/videos/real'; sim = ROOT / 'static/videos/sim'
    plan = []
    def add(name, fn, *a, **k):
        p = WORK / f'{len(plan):02d}_{name}.mp4'; fn(p, *a, **k); plan.append(p); print('built', p.name, f'{dur_of(p):.1f}s')
    add('title', scene_title_clean)
    add('problem', scene_statement,
        'Behavior cloning learns each task **as a whole**,\nso new **combinations** of familiar skills need new demonstrations.')
    add('idea_stmt', scene_statement,
        'We learn **reusable action adapters** from demonstrations\nand **recombine** them for new tasks.')
    a_aspect = (A_BOX[3] - A_BOX[1]) / (A_BOX[2] - A_BOX[0]); b_aspect = (B_BOX[3] - B_BOX[1]) / (B_BOX[2] - B_BOX[0])
    KA, KB = 1.3, 1.4    # the method part gets more screen time
    add('idea', scene_figure, 'Our idea', 'Learn reusable adapters, then recombine them', None, lambda w: anim_A(w, KA), a_aspect, 6.4 * KA,
        [(0.0, 'Adapters learn **reusable parts** of the demonstrations, and a router **recombines** them.')])
    add('method', scene_figure, 'How it works', 'Sparse coding over a dictionary of LoRA adapters', None, lambda w: anim_B(w, KB), b_aspect, 11.0 * KB,
        [(0.0, '**1. Sparse weight estimation**: OMP picks a few adapters for each action.'),
         (3.4 * KB, '**2. Dictionary learning**: The chosen adapters are trained through their mix.'),
         (6.2 * KB, '**3. Router learning**: A router learns to predict that choice from the input.')])
    R = 360 / 976; S = 480 / 976
    add('adapters_stmt', scene_statement,
        'Without any **phase labels**, each adapter learns\na **distinct part** of manipulation.', 4.6)
    add('adapters', scene_clip, ROOT / 'static/videos/adapters.mp4', 'What the adapters learn',
        'Each adapter is tied to a part of manipulation',
        'Names are given after training, based on when each adapter is used.')
    add('results_stmt', scene_statement,
        'Ours performs well on **unseen tasks**,\nboth on a **real robot** and in **simulation**.', 4.6)
    add('real_pot', scene_compare, real / 'real_paper_pot_lid.mp4', 2, 'Real robot',
        'Put the crumpled paper in the pot, then close the lid',
        'In training, the crumpled paper only goes **into the basket**, and the lid only closes over **the tennis ball**.',
        'Success over 50 trials:  **Ours 88%**  vs  π0.5-LoRA 68%', '6×', R)
    add('real_button', scene_compare, real / 'real_tennis_basket_button.mp4', 2, 'Real robot',
        'Put the tennis ball in the basket, then press the green button',
        'Two steps that are **never performed together** in training.',
        'Success over 50 trials:  **Ours 70%**  vs  π0.5-LoRA 52%', '6×', R)
    add('chart', scene_chart)

    durs = [dur_of(p) for p in plan]
    inputs = sum([['-i', str(p)] for p in plan], [])
    fc, prev, off = [], '[0:v]', 0.0
    for i in range(1, len(plan)):
        off += durs[i - 1] - XF
        out = f'[x{i}]' if i < len(plan) - 1 else '[vout]'
        fc.append(f'{prev}[{i}:v]xfade=transition=fade:duration={XF}:offset={off:.3f}{out}')
        prev = out
    total = sum(durs) - XF * (len(plan) - 1)
    fc[-1] = fc[-1].replace('[vout]', f'[xl];[xl]fade=t=out:st={total - 0.7:.2f}:d=0.7:color=white[vout]')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', *inputs, '-filter_complex', ';'.join(fc), '-map', '[vout]', '-an',
                    '-c:v', 'libx264', '-preset', 'slow', '-crf', '22', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(OUT)],
                   check=True)
    print('wrote', OUT, f'{dur_of(OUT):.1f}s', f'{OUT.stat().st_size / 1e6:.1f} MB')

if __name__ == '__main__':
    main()
