"""分析一首歌的拍点、小节、调、和弦、段落，输出 JSON 给编曲脚本用。

用法: venv/bin/python 钢琴改编/analyze_song.py 伴奏.wav 主唱干声.wav 输出.json
  伴奏.wav     用 vocal_chain.py 得到的 1_伴奏.wav（和弦、拍点从这里分析）
  主唱干声.wav 3_主唱_干声.wav（判断哪里有人唱，用于划分段落）
"""
import sys, json, numpy as np, librosa

inst_path, vox_path, out_path = sys.argv[1:4]
SR = 22050
y, _ = librosa.load(inst_path, sr=SR, mono=True)
v, _ = librosa.load(vox_path, sr=SR, mono=True)
dur = len(y) / SR
HOP = 512

# ---------- beats ----------
yh, yp = librosa.effects.hpss(y)
onset = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
tempo, beats = librosa.beat.beat_track(onset_envelope=onset, sr=SR, hop_length=HOP, start_bpm=75, tightness=200)
bt = librosa.frames_to_time(beats, sr=SR, hop_length=HOP)
ibi = np.diff(bt)
print(f"tempo {float(np.atleast_1d(tempo)[0]):.1f} BPM | beats {len(bt)} | IBI median {np.median(ibi):.3f}s "
      f"(={60/np.median(ibi):.1f} BPM), p5-p95 {np.percentile(ibi,5):.3f}-{np.percentile(ibi,95):.3f}s")
# local tempo drift over the song (8-beat windows)
loc = [60 / np.median(ibi[i:i + 8]) for i in range(0, len(ibi) - 8, 8)]
print("local BPM by 8-beat window:", " ".join(f"{x:.0f}" for x in loc))

# ---------- chroma per beat ----------
C = librosa.feature.chroma_cqt(y=yh, sr=SR, hop_length=HOP, bins_per_octave=36)
# bass chroma: CQT restricted to low register
cq = np.abs(librosa.cqt(yh, sr=SR, hop_length=HOP, fmin=librosa.note_to_hz("C1"), n_bins=36, bins_per_octave=12))
bass = np.zeros((12, cq.shape[1]))
for k in range(cq.shape[0]): bass[k % 12] += cq[k]
bounds = np.r_[beats, C.shape[1]]
Cb = np.stack([C[:, a:b].mean(1) if b > a else C[:, a] for a, b in zip(bounds[:-1], bounds[1:])], 1)
Bb = np.stack([bass[:, a:b].mean(1) if b > a else bass[:, a] for a, b in zip(bounds[:-1], bounds[1:])], 1)
Cb /= Cb.max(0, keepdims=True) + 1e-9
Bb /= Bb.max(0, keepdims=True) + 1e-9

# ---------- key (Krumhansl) ----------
maj = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
mnr = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
prof = Cb.mean(1)
scores = [(np.corrcoef(prof, np.roll(maj, k))[0, 1], k, "major") for k in range(12)] + \
         [(np.corrcoef(prof, np.roll(mnr, k))[0, 1], k, "minor") for k in range(12)]
scores.sort(reverse=True)
NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
_, ktonic, kmode = scores[0]
print("key candidates:", ", ".join(f"{NAMES[k]} {m} ({s:.2f})" for s, k, m in scores[:3]))
tonic_major = ktonic if kmode == "major" else (ktonic + 3) % 12   # relative major for diatonic set

# ---------- chord templates (diatonic + common borrowed) ----------
def triad(root, q):
    iv = {"": [0, 4, 7], "m": [0, 3, 7], "dim": [0, 3, 6]}[q]
    t = np.zeros(12); t[[(root + i) % 12 for i in iv]] = 1; return t
deg = [(0, ""), (2, "m"), (4, "m"), (5, ""), (7, ""), (9, "m"),          # I ii iii IV V vi
       (2, ""), (4, ""), (10, ""), (5, "m"), (8, ""), (9, "")]           # II III bVII iv bVI VI (borrowed / secondary)
prior = np.array([1.0] * 6 + [0.55] * 6)
labels, T = [], []
for (iv, q) in deg:
    r = (tonic_major + iv) % 12
    labels.append((r, q)); T.append(triad(r, q))
T = np.array(T); T /= np.linalg.norm(T, axis=1, keepdims=True)
cn = Cb / (np.linalg.norm(Cb, axis=0, keepdims=True) + 1e-9)
emis = T @ cn                                                    # cosine similarity
emis += 0.25 * np.array([[Bb[r, j] for j in range(Bb.shape[1])] for r, q in labels])  # bass agrees with root
emis *= prior[:, None] ** 0.3

# ---------- downbeat phase: chord changes should land on bar starts (4/4) ----------
best_raw = emis.argmax(0)
changes = np.r_[0, (best_raw[1:] != best_raw[:-1]).astype(int)]
novelty = np.r_[0, np.linalg.norm(np.diff(Cb, axis=1), axis=0)]
phase_score = [changes[p::4].mean() + novelty[p::4].mean() for p in range(4)]
phase = int(np.argmax(phase_score))
if len(sys.argv) > 4:                      # 手动指定小节起点（0-3），自动判断两种相位分数接近时用
    phase = int(sys.argv[4])
print("downbeat phase scores:", [f"{s:.2f}" for s in phase_score], "-> phase", phase)

# ---------- Viterbi over beats; changing chord costs more off the downbeat ----------
n, K = emis.shape[1], emis.shape[0]
logp = np.log(np.clip(emis, 1e-3, None) * 4)
D = np.full((n, K), -1e9); P = np.zeros((n, K), int)
D[0] = logp[:, 0]
for j in range(1, n):
    on_bar = (j - phase) % 4 == 0
    half = (j - phase) % 2 == 0
    pen = 0.15 if on_bar else (0.9 if half else 2.5)
    trans = D[j - 1][:, None] - pen * (1 - np.eye(K))
    P[j] = trans.argmax(0); D[j] = trans.max(0) + logp[:, j]
path = [int(D[-1].argmax())]
for j in range(n - 1, 0, -1): path.append(int(P[j, path[-1]]))
path = path[::-1]
chord_names = [NAMES[labels[k][0]] + labels[k][1] for k in path]

# ---------- bars ----------
bar_starts = list(range(phase, n, 4))
if phase > 0: bar_starts = [phase - 4] + bar_starts      # pickup bar (negative index padded)
bars = []
for bi, s in enumerate(bar_starts):
    idx = [j for j in range(s, s + 4) if 0 <= j < n]
    if not idx: continue
    t0 = float(bt[idx[0]]) if s >= 0 else max(0.0, float(bt[0] - (4 - len(idx)) * np.median(ibi)))
    halves = [[j for j in idx if (j - s) < 2], [j for j in idx if (j - s) >= 2]]
    hc = []
    for h in halves:
        if h:
            vals, cnt = np.unique([chord_names[j] for j in h], return_counts=True)
            hc.append(str(vals[cnt.argmax()]))
        else:
            hc.append(hc[-1] if hc else chord_names[idx[0]])
    bars.append(dict(start=t0, beats=[float(bt[j]) for j in idx], chords=hc))
for i in range(len(bars) - 1): bars[i]["end"] = bars[i + 1]["start"]
bars[-1]["end"] = float(min(dur, bars[-1]["beats"][-1] + np.median(ibi)))

# ---------- sections: vocal activity + accompaniment energy ----------
vr = librosa.feature.rms(y=v, hop_length=HOP)[0]
vr_db = librosa.amplitude_to_db(vr + 1e-9, ref=1.0); vr_db -= np.percentile(vr_db, 95)   # 0 dB = 正常演唱音量
ir = librosa.feature.rms(y=y, hop_length=HOP)[0]
ft = librosa.frames_to_time(np.arange(len(vr)), sr=SR, hop_length=HOP)
for b in bars:
    m = (ft >= b["start"]) & (ft < b["end"])
    b["vocal"] = bool(np.mean(vr_db[m] > -20) > 0.3) if m.any() else False
    b["energy"] = float(np.mean(ir[m])) if m.any() else 0.0
E = np.array([b["energy"] for b in bars]); E = (E - E.min()) / (np.ptp(E) + 1e-9)
for b, e in zip(bars, E): b["energy"] = round(float(e), 3)

json.dump(dict(duration=dur, bpm=float(60 / np.median(ibi)), key=f"{NAMES[ktonic]} {kmode}", phase=phase,
               bars=bars), open(out_path, "w"), ensure_ascii=False, indent=1)
print(f"\nkey {NAMES[ktonic]} {kmode} | bars {len(bars)}")
for i, b in enumerate(bars):
    print(f"{i:3d} {b['start']:6.1f}s  {'♪' if b['vocal'] else ' '}  E{b['energy']:.2f}  {b['chords'][0]:>4} {b['chords'][1]:>4}")
