"""Looping clip for the Analysis section: one LIBERO-OOD training demo next to the router's use of four adapters.

Data: the LIBERO-OOD Ours checkpoint (vla ckpt libero3_ksvd_n8_t2_prior003_estepinstr003_step10000) was run offline on
training demos; vla/experiments/role_1128/L3/profile/profile.npz holds its router weights for 8 adapters at every 2nd frame
of 60 demos (see vla/experiments/role_1128/EXPERT_ROLES.md). The four adapters shown are the ones the paper's analysis
paragraph names: E4 is used while the gripper is open, E6 when it closes on an object, E5 while the held object is carried,
E0 and E1 when it opens to release (summed here). A column is the adapter's weight divided by its mean weight over all
profiled frames (1 = average use), smoothed over 5 frames.

Episode 1070 ("pick up the tomato sauce and place it in the basket") is the demo where the top column follows the
gripper-defined phases most closely (84% of frames). Over the 55 profiled demos with one close and one open the mean is
40% (25% by chance), so this is the clearest example, not a typical one.
Run: python tools/make_adapter_video.py   (from project_page/; needs the HuggingFaceVLA/libero parquet cache)
"""
import glob, io, subprocess
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
PROFILE = Path('/mnt/data1/yeonwoo/vla/experiments/role_1128/L3/profile/profile.npz')
HF = Path('/mnt/data1/yeonwoo/.cache/huggingface/hub/datasets--HuggingFaceVLA--libero/snapshots')
EP = 1070
FRAMES = ROOT / 'tools/_adapter_build' / f'ep{EP}'
OUT = ROOT / 'static/videos/adapters.mp4'
FONTS = ROOT / 'tools/fonts'
W, H, FPS, SPEED = 1920, 860, 30, 1.5
SRC_FPS = 10   # LIBERO demos are 10 Hz

INK, INK2, MUTED, LINE = (17, 17, 17), (60, 60, 67), (120, 120, 126), (232, 232, 236)
ROLES = [  # label, sub-label, adapters, colour
    ('Reach', 'gripper open', [4], (240, 108, 120)),
    ('Grasp', 'gripper closes', [6], (242, 207, 126)),
    ('Carry', 'object held', [5], (169, 189, 134)),
    ('Release', 'gripper opens', [0, 1], (78, 108, 52)),
]
def font(n, s): return ImageFont.truetype(str(FONTS / f'{n}.ttf'), s)
F = {'h': font('InterTight-SemiBold', 44), 'sub': font('InterTight-Medium', 24), 'lab': font('InterTight-Bold', 30),
     'lab2': font('InterTight-Medium', 23), 'val': font('InterTight-SemiBold', 24), 'tick': font('InterTight-Medium', 21),
     'seg': font('InterTight-SemiBold', 20)}

def ease(t): t = min(max(t, 0), 1); return 1 - (1 - t) ** 3
def mix(c, a): return tuple(int(255 + (v - 255) * a) for v in c)

def extract_frames():
    if len(list(FRAMES.glob('main_*.png'))) > 0: return
    import pyarrow.parquet as pq
    FRAMES.mkdir(parents=True, exist_ok=True)
    for f in sorted(glob.glob(str(next(HF.iterdir()) / 'data/chunk-000/*.parquet'))):
        e = pq.read_table(f, columns=['episode_index'])['episode_index'].to_numpy()
        if e.min() <= EP <= e.max(): break
    t = pq.read_table(f, columns=['observation.images.image', 'episode_index', 'frame_index']).to_pandas()
    for _, r in t[t.episode_index == EP].iterrows():
        Image.open(io.BytesIO(r['observation.images.image']['bytes'])).save(FRAMES / f'main_{r.frame_index:04d}.png')

def lifts():
    d = np.load(PROFILE); R, ep, off, A = d['router'], d['episode'], d['offset'], d['action']
    mu = R.mean(0); m = ep == EP; o = off[m]; r = R[m]; n = int(d['ep_len'][m][0])
    L = np.stack([r[:, ks].sum(1) / mu[ks].sum() for _, _, ks, _ in ROLES], 1)
    L = np.stack([np.interp(np.arange(n), o, L[:, j]) for j in range(4)], 1)
    k = 5; L = np.stack([np.convolve(np.pad(L[:, j], k // 2, mode='edge'), np.ones(k) / k, mode='valid') for j in range(4)], 1)
    g = A[m][:, 6]; s = (g > 0).astype(int); ch = np.where(np.diff(s) != 0)[0]
    close = int(o[ch[0] + 1]); opn = int(o[ch[1] + 1])
    return L, close, opn, n

def main():
    extract_frames()
    L, close, opn, n = lifts()
    top = L.argmax(1)
    imgs = [Image.open(FRAMES / f'main_{i:04d}.png').convert('RGB') for i in range(n)]
    S = 560; ix, iy = 80, 60
    mask = Image.new('L', (S, S), 0); ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], 24, fill=255)
    px0, px1 = 760, 1840                      # right panel
    base, hmax, lmax = 572, 400, 3.0          # column baseline, height of lmax (labels end level with the demo frame)
    cw = 112; slot = (px1 - px0) / 4
    tx0, tx1, ty = 80, 1840, 760              # timeline
    def fx(f): return tx0 + (tx1 - tx0) * f / (n - 1)
    hold = 1.4; total = n / SRC_FPS / SPEED + hold
    hi_state = np.zeros(4)
    proc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS),
                             '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '20', '-pix_fmt', 'yuv420p',
                             '-movflags', '+faststart', str(OUT)], stdin=subprocess.PIPE)
    for k in range(int(total * FPS)):
        t = k / FPS; fpos = min(t * SRC_FPS * SPEED, n - 1); f = int(fpos); fr = fpos - f
        lv = L[f] * (1 - fr) + L[min(f + 1, n - 1)] * fr
        hi_state += (np.eye(4)[top[f]] - hi_state) * 0.25
        im = Image.new('RGB', (W, H), 'white'); d = ImageDraw.Draw(im)
        im.paste(imgs[f].resize((S, S), Image.LANCZOS), (ix, iy), mask)
        d.text((ix + S / 2, iy + S + 18), 'Pick up the tomato sauce and place it in the basket', font=F['tick'], fill=MUTED, anchor='ma')
        d.text(((px0 + px1) / 2, iy + 2), 'Router weight of each adapter', font=F['h'], fill=INK, anchor='ma')
        ya = base - hmax / lmax                 # the "average use" line
        for xx in range(px0, px1, 18): d.line([(xx, ya), (min(xx + 9, px1), ya)], fill=(205, 205, 210), width=2)
        d.text((px0 - 16, ya), 'average', font=F['tick'], fill=MUTED, anchor='rm')
        d.line([(px0, base), (px1, base)], fill=LINE, width=2)
        for j, (lab, sub, _, col) in enumerate(ROLES):
            cx = px0 + slot * (j + 0.5); h = max(min(lv[j], lmax), 0.02) / lmax * hmax
            a = 0.35 + 0.65 * hi_state[j]
            d.rounded_rectangle([cx - cw / 2, base - h, cx + cw / 2, base], min(cw / 2, h / 2, 18), fill=mix(col, a))
            d.text((cx, base - h - 10), f'{lv[j]:.1f}×', font=F['val'], fill=INK2 if hi_state[j] > 0.5 else MUTED, anchor='mb')
            d.text((cx, base + 20), lab, font=F['lab'], fill=INK if hi_state[j] > 0.5 else MUTED, anchor='ma')
        # timeline: the adapter on top at each frame, revealed up to the playhead
        d.rounded_rectangle([tx0, ty - 14, tx1, ty + 14], 14, fill=(244, 244, 246))
        tl = Image.new('RGB', (W, H), 'white'); dt = ImageDraw.Draw(tl)
        s0 = 0
        for i in range(1, n + 1):
            if i == n or top[i] != top[s0]:
                x0, x1 = fx(s0) - (0 if s0 == 0 else 0.5), fx(min(i, n - 1))
                dt.rectangle([x0, ty - 14, x1, ty + 14], fill=ROLES[top[s0]][3]); s0 = i
        tmask = Image.new('L', (W, H), 0)
        ImageDraw.Draw(tmask).rounded_rectangle([tx0, ty - 14, max(fx(fpos), tx0 + 28), ty + 14], 14, fill=255)
        im.paste(tl, (0, 0), tmask); d = ImageDraw.Draw(im)
        for fe, name in [(close, 'gripper closes'), (opn, 'gripper opens')]:
            x = fx(fe); d.line([(x, ty - 26), (x, ty + 26)], fill=INK2, width=2)
            d.text((x, ty + 34), name, font=F['tick'], fill=MUTED, anchor='ma')
        x = fx(fpos); d.ellipse([x - 11, ty - 11, x + 11, ty + 11], fill='white', outline=INK, width=3)
        d.text((tx0, ty - 30), 'Top adapter over the demonstration', font=F['tick'], fill=MUTED, anchor='lb')
        proc.stdin.write(im.tobytes())
    proc.stdin.close(); proc.wait()
    print('wrote', OUT, f'{total:.1f}s', f'{OUT.stat().st_size / 1e6:.1f} MB')

if __name__ == '__main__':
    main()
