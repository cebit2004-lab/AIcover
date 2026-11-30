import sys, numpy as np, librosa, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Arial Unicode MS", "Heiti SC"]
out = sys.argv[1]
y, sr = librosa.load(out + "/song.wav", sr=22050, mono=True)

# REPET-SIM vocal separation (librosa docs recipe)
S_full, phase = librosa.magphase(librosa.stft(y, n_fft=2048, hop_length=512))
S_filter = librosa.decompose.nn_filter(S_full, aggregate=np.median, metric="cosine",
                                       width=int(librosa.time_to_frames(2, sr=sr, hop_length=512)))
S_filter = np.minimum(S_full, S_filter)
mask_v = librosa.util.softmask(S_full - S_filter, 10 * S_filter, power=2)
v = librosa.istft(mask_v * S_full * phase, hop_length=512, length=len(y))

hop = 128
f0, vflag, vprob = librosa.pyin(v, fmin=150, fmax=1000, sr=sr, frame_length=2048, hop_length=hop, resolution=0.01, n_thresholds=100)
t = librosa.times_like(f0, sr=sr, hop_length=hop)
ok = vflag & (vprob > 0.25) & np.isfinite(f0)
midi = librosa.hz_to_midi(np.where(ok, f0, np.nan))
print(f"voiced frames {ok.sum()} / {len(ok)}  ({ok.mean()*100:.0f}%)")

# deviation from nearest semitone (tuning tightness), using A4 offset estimated from data
dev = (midi[ok] - np.round(midi[ok])) * 100
offset = np.angle(np.mean(np.exp(2j * np.pi * dev / 100))) / (2 * np.pi) * 100
dev = ((dev - offset + 50) % 100) - 50
print(f"tuning offset {offset:+.1f} cents; |dev| median {np.median(np.abs(dev)):.1f} c, within ±10c: {np.mean(np.abs(dev)<10)*100:.0f}%, within ±20c: {np.mean(np.abs(dev)<20)*100:.0f}%")

# split into notes: contiguous voiced runs, break when jump > 0.8 semitone
fps = sr / hop
notes = []
start = None
for i in range(len(ok)):
    if ok[i] and start is None: start = i
    elif start is not None and (not ok[i] or abs(midi[i] - midi[i-1]) > 0.8):
        if i - start > 0.35 * fps: notes.append((start, i))
        start = ok[i] and i or None
stab, vib_ext, vib_rate, steady = [], [], [], []
for a, b in notes:
    m = midi[a:b]
    core = m[int(len(m)*.2): int(len(m)*.9)]
    if len(core) < 20: continue
    trend = np.polyval(np.polyfit(np.arange(len(core)), core, 2), np.arange(len(core)))
    r = (core - trend) * 100
    stab.append(np.std(r))
    # vibrato: dominant 3-9 Hz oscillation
    spec = np.abs(np.fft.rfft(r * np.hanning(len(r)), n=4096)); fr = np.fft.rfftfreq(4096, 1/fps)
    band = (fr > 3) & (fr < 9)
    if band.any() and spec[band].max() > 3 * np.median(spec[(fr > 1) & (fr < 20)]):
        vib_rate.append(fr[band][np.argmax(spec[band])]); vib_ext.append(np.ptp(r) / 2)
print(f"sustained notes analysed: {len(stab)}")
print(f"residual pitch wobble (std, cents): median {np.median(stab):.1f}, p10 {np.percentile(stab,10):.1f}, p90 {np.percentile(stab,90):.1f}")
print(f"notes with clear vibrato: {len(vib_rate)} ({len(vib_rate)/max(1,len(stab))*100:.0f}%)")
if vib_rate:
    print(f"vibrato rate Hz: median {np.median(vib_rate):.2f}, IQR {np.percentile(vib_rate,25):.2f}-{np.percentile(vib_rate,75):.2f}")
    print(f"vibrato extent cents: median {np.median(vib_ext):.0f}, IQR {np.percentile(vib_ext,25):.0f}-{np.percentile(vib_ext,75):.0f}")

fig, axes = plt.subplots(3, 1, figsize=(14, 11))
for ax, (s, e) in zip(axes[:2], [(30, 45), (150, 165)]):
    m = (t >= s) & (t < e)
    ax.plot(t[m], midi[m], ".", ms=2)
    lo, hi = np.nanmin(midi[m]) if np.any(np.isfinite(midi[m])) else 60, np.nanmax(midi[m]) if np.any(np.isfinite(midi[m])) else 72
    for k in range(int(lo) - 1, int(hi) + 2): ax.axhline(k + offset/100, color="grey", lw=.4, alpha=.5)
    ax.set_title(f"人声音高曲线 {s}–{e}s（灰线 = 半音格）"); ax.set_ylabel("MIDI 音高")
axes[2].hist(dev, bins=100, range=(-50, 50)); axes[2].set_xlabel("偏离最近半音（音分）")
axes[2].set_title("全曲人声音高偏离分布（越尖 = 修音越重或越像机器）")
fig.tight_layout(); fig.savefig(out + "/pitch.png", dpi=90)
