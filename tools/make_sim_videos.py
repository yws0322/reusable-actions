"""Side-by-side LIBERO comparison clips for the project page: [pi0.5-LoRA | Ours] on the SAME initial state.

Both policies were rolled out with the same episode seeds (seed + task*10000 + episode), so episode k of a task starts from
the same scene for both. Each pair below is an episode where Ours succeeds and pi0.5-LoRA fails. Ours stops at success, so its
last frame is held until the baseline reaches the step cap. Played at 2x. Labels and badges are drawn by the page, not burned in.
Run: python tools/make_sim_videos.py   (from project_page/, needs ffmpeg)
"""
import json, subprocess
from pathlib import Path

CK = Path('/mnt/data1/yeonwoo/vla/ckpt')
OUT = Path(__file__).resolve().parents[1] / 'static/videos/sim'
O3 = CK / 'rollout_router_soft_n50/libero3_ksvd_n8_t2_prior003_estepinstr003_step10000'
B3 = CK / 'rollout_force0_n50/libero3_n1_sem_r128_noaug_step10000'
# second evaluation seed (both policies were also rolled out with --seed 2, again on shared initial states)
O3s2 = CK / 'rollout_router_soft_n50_seed2/libero3_ksvd_n8_t2_prior003_estepinstr003_step10000'
B3s2 = CK / 'rollout_force0_n50_seed2/libero3_n1_sem_r128_noaug_step10000'
O90 = CK / 'rollout_router_soft_n50/libero90_ksvd_n8_noaug_t2_prior003_estepinstr0002_hinit_step40000'
B90 = CK / 'rollout_force0_n50/libero90_sem_n1r128_noaug_step40000'
FS = CK / 'fewshot'
O1 = FS / 'libero90_ksvd_n8_noaug_t2_prior003_estepinstr0002_hinit_step40000_allexpjoint1shot_s20_lr1e4/rollout_router_soft_n50/ckpt'
B1 = FS / 'libero90_sem_n1r128_noaug_step40000_expert1shot_s20_lr1e4/rollout_force0_n50/ckpt'
O5 = FS / 'libero90_ksvd_n8_noaug_t2_prior003_estepinstr0002_hinit_step40000_allexpjoint5shot_s100_lr1e4/rollout_router_soft_n50/ckpt'
B5 = FS / 'libero90_sem_n1r128_noaug_step40000_expert5shot/rollout_force0_n50/ckpt'

# (output name, ours root, baseline root, suite, task, episode)
PAIRS = [
    ('ood_wine_bowl',         O3,   B3,   'libero_goal_ood',    7, 0),
    ('ood_bowl_center_stove', O3,   B3,   'libero_spatial_ood', 1, 0),
    ('l10_0shot_soup_cheese', O90,  B90,  'libero_10',          7, 1),
    ('l10_1shot_book_caddy',  O1,   B1,   'libero_10',          5, 1),
    ('l10_5shot_soup_tomato', O5,   B5,   'libero_10',          0, 0),
]

def episode(root, suite, task, ep):
    eps, vids = [], []
    for f in sorted((root / suite / f'task{task:02d}').rglob('results.json')):
        for v in json.load(open(f))['tasks'].values():
            eps += v['episodes']
    vids = sorted((root / suite / f'task{task:02d}').rglob(f'task{task:02d}_ep{ep:02d}.mp4'))
    return eps[ep], vids[0]

OUT.mkdir(parents=True, exist_ok=True)
for name, O, B, suite, task, ep in PAIRS:
    eo, vo = episode(O, suite, task, ep)
    eb, vb = episode(B, suite, task, ep)
    assert eo['seed'] == eb['seed'], (name, eo['seed'], eb['seed'])
    assert eo['success'] and not eb['success'], (name, eo['success'], eb['success'])
    dur = max(eo['steps'], eb['steps']) / 20 / 2 + 0.6          # 20 fps rollouts, played at 2x, short hold at the end
    fc = ('[0:v]scale=480:480:flags=lanczos,setpts=PTS/2,tpad=stop_mode=clone:stop_duration=60,pad=496:480:0:0:white[a];'
          '[1:v]scale=480:480:flags=lanczos,setpts=PTS/2,tpad=stop_mode=clone:stop_duration=60[b];'
          f'[a][b]hstack=inputs=2,trim=duration={dur:.2f},fps=30,format=yuv420p[v]')
    out = OUT / f'{name}.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(vb), '-i', str(vo), '-filter_complex', fc, '-map', '[v]',
                    '-an', '-c:v', 'libx264', '-preset', 'slow', '-crf', '24', '-movflags', '+faststart', str(out)], check=True)
    print(f'{name}: seed {eo["seed"]}  ours {eo["steps"]} steps ok, baseline {eb["steps"]} steps fail -> {out.name} '
          f'({out.stat().st_size/1e6:.1f} MB, {dur:.1f}s)')
