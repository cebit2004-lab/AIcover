import sys, numpy as np, librosa, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Arial Unicode MS", "Heiti SC"]
vocal_path, out = sys.argv[1], sys.argv[2]
sr = 22050
v, _ = librosa.load(vocal_path, sr=sr, mono=True)

hop = 128
fps = sr / hop
f0, vflag, vprob = librosa.pyin(v, fmin=100, fmax=1100, sr=sr, frame_length=2048, hop_length=hop,
                                resolution=0.01, n_thresholds=100)
t = librosa.times_like(f0, sr=sr, hop_length=hop)
ok = vflag & np.isfinite(f0) & (np.nan_to_num(f0) > 106)
midi = np.where(ok, librosa.hz_to_midi(np.where(ok, f0, 1.0)), np.nan)
print(f"voiced frames: {ok.mean()*100:.0f}% of song ({ok.sum()/fps:.0f}s of singing)")
np.savez(out + "/f0.npz", t=t, midi=midi, ok=ok, vprob=vprob)

# --- 1. tuning tightness ---
dev = (midi[ok] - np.round(midi[ok])) * 100
offset = np.angle(np.mean(np.exp(2j * np.pi * dev / 100))) / (2 * np.pi) * 100
dev = ((dev - offset + 50) % 100) - 50
print(f"[tuning] ref offset {offset:+.1f}c | |dev| median {np.median(np.abs(dev)):.1f}c | within ±10c {np.mean(np.abs(dev)<10)*100:.0f}% | ±25c {np.mean(np.abs(dev)<25)*100:.0f}%")

# --- 2. notes: voiced runs split at abrupt jumps ---
notes, s = [], None
for i in range(1, len(ok)):
    if ok[i] and s is None:
        s = i
    elif s is not None and (not ok[i] or abs(midi[i] - midi[i - 1]) > 0.6):
        if i - s >= 0.4 * fps: notes.append((s, i))
        s = i if ok[i] else None

wob, jit, vrate, vext, has_vib, onset_glide = [], [], [], [], [], []
for a, b in notes:
    m = midi[a:b] * 100
    core = m[int(len(m) * .25): int(len(m) * .9)]
    if len(core) < 0.25 * fps: continue
    x = np.arange(len(core))
    r = core - np.polyval(np.polyfit(x, core, 2), x)
    wob.append(np.std(r))
    # micro-jitter: frame-to-frame differences after smoothing away vibrato (>15 Hz component)
    sm = np.convolve(core, np.ones(9) / 9, "same")
    jit.append(np.std((core - sm)[5:-5]))
    n = 8192
    spec = np.abs(np.fft.rfft(r * np.hanning(len(r)), n=n)); fr = np.fft.rfftfreq(n, 1 / fps)
    band = (fr > 3.5) & (fr < 8.5); ref = (fr > 0.5) & (fr < 25)
    v_on = spec[band].max() > 4 * np.median(spec[ref]) and np.std(r) > 8
    has_vib.append(v_on)
    if v_on:
        vrate.append(fr[band][np.argmax(spec[band])])
        vext.append(np.sqrt(2) * np.std(r))
    # onset glide: cents travelled in the first 80 ms relative to the note's settled pitch
    head = m[: int(0.08 * fps)]
    onset_glide.append(abs(np.median(core) - head[0]))

wob, jit, vrate, vext = map(np.array, (wob, jit, vrate, vext))
print(f"[notes] sustained notes analysed: {len(wob)}")
print(f"[wobble] residual std on sustained notes (cents): p10 {np.percentile(wob,10):.1f} | median {np.median(wob):.1f} | p90 {np.percentile(wob,90):.1f}")
print(f"[jitter] fast micro-jitter (cents): p10 {np.percentile(jit,10):.2f} | median {np.median(jit):.2f} | p90 {np.percentile(jit,90):.2f}")
print(f"[vibrato] notes with vibrato: {np.mean(has_vib)*100:.0f}%")
if len(vrate):
    print(f"[vibrato] rate Hz median {np.median(vrate):.2f}, IQR {np.percentile(vrate,25):.2f}-{np.percentile(vrate,75):.2f}, CV {np.std(vrate)/np.mean(vrate)*100:.0f}%")
    print(f"[vibrato] extent ±cents median {np.median(vext):.0f}, IQR {np.percentile(vext,25):.0f}-{np.percentile(vext,75):.0f}, CV {np.std(vext)/np.mean(vext)*100:.0f}%")
print(f"[onset] start-of-note glide (cents): median {np.median(onset_glide):.0f}, p90 {np.percentile(onset_glide,90):.0f}")

# --- 3. breaths before phrases ---
H = 512
S = np.abs(librosa.stft(v, n_fft=2048, hop_length=H))
fq = librosa.fft_frequencies(sr=sr, n_fft=2048)
hf = librosa.amplitude_to_db(S[(fq > 1000) & (fq < 8000)].mean(0) + 1e-10)
ft = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=H)
vo = np.interp(ft, t, ok.astype(float)) > 0.5
floor = np.median(hf[vo])  # reference = typical singing level in 1-8 kHz
phr, s = [], None
voiced_t = t[ok]
gaps = np.where(np.diff(voiced_t) > 0.35)[0]
onsets = np.r_[voiced_t[0], voiced_t[gaps + 1]]
prev_end = np.r_[0, voiced_t[gaps]]
breath = []
for on, pe in zip(onsets, prev_end):
    w = (ft > max(pe + 0.05, on - 0.8)) & (ft < on - 0.04) & ~vo
    if w.sum() < 3: continue
    nxt = (ft >= on) & (ft < on + 0.5) & vo
    if nxt.sum() < 3: continue
    breath.append(np.max(hf[w]) - np.median(hf[nxt]))
breath = np.array(breath)
print(f"[breath] phrase starts: {len(breath)}; loudest 1-8kHz noise in the gap before each, relative to singing level: median {np.median(breath):.0f} dB, p25 {np.percentile(breath,25):.0f}, p75 {np.percentile(breath,75):.0f}; within -30 dB of singing: {np.mean(breath>-30)*100:.0f}%; below -50 dB (near-silent): {np.mean(breath<-50)*100:.0f}%")

# --- plots ---
fig, axes = plt.subplots(4, 1, figsize=(14, 16))
for ax, (a, b) in zip(axes[:2], [(30, 42), (150, 162)]):
    m = (t >= a) & (t < b)
    ax.plot(t[m], midi[m], ".", ms=1.5)
    yy = midi[m][np.isfinite(midi[m])]
    if len(yy):
        for k in range(int(yy.min()) - 1, int(yy.max()) + 2): ax.axhline(k + offset / 100, color="grey", lw=.4, alpha=.5)
    ax.set_title(f"Demucs 分离人声的音高曲线 {a}–{b}s（灰线 = 半音格）"); ax.set_ylabel("MIDI")
axes[2].hist(dev, bins=100, range=(-50, 50)); axes[2].set_title("全曲音高偏离最近半音的分布（音分）")
best = np.argmax([b - a for a, b in notes])
a, b = notes[best]
axes[3].plot(t[a:b], midi[a:b] * 100 - np.nanmedian(midi[a:b] * 100))
axes[3].set_title(f"最长的一个持续音（{t[a]:.1f}s，{(b-a)/fps:.2f}s 长）的音高起伏，单位音分"); axes[3].grid(alpha=.3)
fig.tight_layout(); fig.savefig(out + "/vocal_pitch.png", dpi=85)

# vocal-stem spectrogram for visual breath check
seg = v[int(29.5 * sr): int(42 * sr)]
Sz = librosa.amplitude_to_db(np.abs(librosa.stft(seg, n_fft=1024, hop_length=128)), ref=np.max)
import librosa.display
fig, ax = plt.subplots(figsize=(14, 5))
librosa.display.specshow(Sz, sr=sr, hop_length=128, x_axis="time", y_axis="linear", ax=ax, vmin=-90, cmap="magma")
ax.set_ylim(0, 11000); ax.set_title("分离人声频谱 29.5–42s（看句与句之间有没有换气的“雾状”噪声）")
fig.tight_layout(); fig.savefig(out + "/vocal_spec.png", dpi=85)
