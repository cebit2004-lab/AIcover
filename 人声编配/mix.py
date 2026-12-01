"""人声 + 吉他 混成试听：人声 −18 LUFS、吉他 −24 LUFS，总线 −16 LUFS，限幅到真峰值 ≤ −1 dBTP，结尾 2 秒淡出，出 wav 和 192k mp3。
人声不加混响。
用法：.venv/bin/python -I 人声编配/mix.py <人声.wav> <吉他.wav> <输出.wav>
"""
import sys, subprocess, numpy as np, soundfile as sf, pyloudnorm as pyln, librosa
from pedalboard import Pedalboard, Limiter
V, G, OUT = sys.argv[1:4]
def load(p, sr=None):
    x, s = sf.read(p, always_2d=True)
    if x.shape[1] == 1: x = np.repeat(x, 2, 1)
    if sr and s != sr: x = librosa.resample(x.T, orig_sr=s, target_sr=sr).T; s = sr
    return x[:, :2], s
v, sr = load(V); g, _ = load(G, sr)
M = pyln.Meter(sr)
def to(x, lufs): return x * 10 ** ((lufs - M.integrated_loudness(x)) / 20)
n = max(len(v), len(g)); v = np.pad(v, ((0, n - len(v)), (0, 0))); g = np.pad(g, ((0, n - len(g)), (0, 0)))
mix = to(to(v, -18) + to(g, -24), -16)
def true_peak(x): return 20 * np.log10(np.abs(librosa.resample(x.T, orig_sr=sr, target_sr=sr * 4)).max())
th = -2.0
for _ in range(10):                                   # 限幅后再把响度拉回 −16，真峰值还超 −1 就把阈值压低再来
    y = Pedalboard([Limiter(threshold_db=th, release_ms=80)])(mix.T.astype(np.float32), sr).T
    y = to(y, -16)
    if true_peak(y) <= -1: break
    th -= 1.0
end = np.nonzero(np.abs(y).max(1) > 1e-4)[0][-1] + int(0.5 * sr); y = y[:end]
f = int(2 * sr); y[-f:] *= np.linspace(1, 0, f)[:, None]
sf.write(OUT, y, sr, subtype='PCM_24')
subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', OUT, '-b:a', '192k', OUT[:-4] + '.mp3'], check=True)
print(f'{OUT}: {len(y)/sr:.1f}s, {M.integrated_loudness(y):.1f} LUFS, 真峰值 {true_peak(y):.1f} dBTP')
