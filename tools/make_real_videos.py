"""Side-by-side real-robot clips for the project page: [pi0.5-LoRA failure | Ours success], top camera, 3x speed.

Episodes come from the evaluation runs in raw_videos/ (50 trials per task and method; outcome from each episode's
annotation.json). Both policies were run on the same sequence of hand-placed scenes: ordered by recording time, trial k of
the Ours run and trial k of the pi0.5-LoRA run start from the same layout (median first-frame object-mask IoU 0.73-0.82
for same-index pairs vs 0.25-0.27 for random pairs). The black-ball runs line up with a shift of 10 (LoRA trial k+10 =
Ours trial k, median IoU 0.74). Each pair below is a same-scene trial where Ours succeeds and pi0.5-LoRA fails.
The shorter clip holds its last frame.
Run: python tools/make_real_videos.py   (from project_page/, needs ffmpeg)
"""
import json, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'raw_videos'
OUT = ROOT / 'static/videos/real'
SPEED = 3.0

PAIRS = [  # (output, lora failure episode, ours success episode) with near-identical starting scenes
    ('real_paper_pot_lid',
     '261130_1518_paper_to_pot_close_lid_n1_30k/episodes/episode_152712_3d2c0e0a',
     '261130_1257_paper_to_pot_close_lid_ours_30k_02/episodes/episode_135415_3f24b62e'),
    ('real_ball_cup',
     '261130_1610_black_ball_to_yellow_cup_n1_30k/episodes/episode_182329_2462a024',
     '261130_1610_black_ball_to_yellow_cup_ours_30k/episodes/episode_164928_9ff647af'),
    ('real_paper_tennis_basket',
     '261129_1757_paper_tennis_basket_n1_30k/episodes/episode_132529_4a47780d',
     '261129_1753_paper_tennis_basket_30k/episodes/episode_224856_709b9f40'),
    ('real_tennis_basket_button',
     '261129_1900_tennis_basket_button_30k_n1/episodes/episode_193519_845443ff',
     '261129_1900_tennis_basket_button_30k_ours/episodes/episode_191611_46542773'),
]

def dur(p):
    return float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(p)],
                                capture_output=True, text=True, check=True).stdout.strip())

OUT.mkdir(parents=True, exist_ok=True)
for name, lora, ours in PAIRS:
    al = json.load(open(RAW / lora / 'annotation.json')); ao = json.load(open(RAW / ours / 'annotation.json'))
    assert al['outcome'] != 'success' and ao['outcome'] == 'success', (name, al['outcome'], ao['outcome'])
    il = json.load(open(RAW / lora / 'policy_instruction.json'))['instruction']
    io = json.load(open(RAW / ours / 'policy_instruction.json'))['instruction']
    assert il == io, (il, io)
    vl, vo = RAW / lora / 'camera_top-images-rgb.mp4', RAW / ours / 'camera_top-images-rgb.mp4'
    total = max(dur(vl), dur(vo)) / SPEED + 0.8
    fc = (f'[0:v]setpts=PTS/{SPEED},scale=480:360:flags=lanczos,tpad=stop_mode=clone:stop_duration=60,pad=496:360:0:0:white[a];'
          f'[1:v]setpts=PTS/{SPEED},scale=480:360:flags=lanczos,tpad=stop_mode=clone:stop_duration=60[b];'
          f'[a][b]hstack=inputs=2,trim=duration={total:.2f},fps=30,format=yuv420p[v]')
    out = OUT / f'{name}.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(vl), '-i', str(vo), '-filter_complex', fc, '-map', '[v]', '-an',
                    '-c:v', 'libx264', '-preset', 'slow', '-crf', '25', '-movflags', '+faststart', str(out)], check=True)
    print(f'{name}: "{io}"  lora {dur(vl):.1f}s fail, ours {dur(vo):.1f}s success -> {out.name} '
          f'({out.stat().st_size / 1e6:.1f} MB, {total:.1f}s)')
