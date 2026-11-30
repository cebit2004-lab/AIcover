import sys, subprocess, numpy as np, librosa, librosa.display, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["PingFang SC", "Arial Unicode MS", "Heiti SC"]

src, out = sys.argv[1], sys.argv[2]
wav = out + "/song.wav"
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-ac", "1", "-ar", "48000", wav], check=True)
y, sr = librosa.load(wav, sr=None, mono=True)
print(f"duration {len(y)/sr:.1f}s sr {sr}")

# 1) full-song spectrogram
S = np.abs(librosa.stft(y, n_fft=4096, hop_length=1024))
D = librosa.amplitude_to_db(S, ref=np.max)
fig, ax = plt.subplots(figsize=(14, 6))
librosa.display.specshow(D, sr=sr, hop_length=1024, x_axis="time", y_axis="linear", ax=ax, vmin=-90, cmap="magma")
ax.set_title("全曲频谱图 (0–24 kHz)")
fig.colorbar(ax.collections[0], ax=ax, format="%+2.0f dB")
fig.tight_layout(); fig.savefig(out + "/spec_full.png", dpi=90); plt.close(fig)

# 2) long-term average spectrum -> cutoff
freqs = librosa.fft_frequencies(sr=sr, n_fft=4096)
loud = S.sum(0) > np.percentile(S.sum(0), 30)
avg = librosa.amplitude_to_db(S[:, loud].mean(1), ref=np.max)
for thr in (-60, -70, -80):
    idx = np.where(avg > thr)[0]
    print(f"highest freq above {thr} dB: {freqs[idx.max()]:.0f} Hz")
band = lambda lo, hi: avg[(freqs >= lo) & (freqs < hi)].mean()
for lo, hi in [(10000, 12000), (12000, 14000), (14000, 16000), (16000, 17000), (17000, 18000), (18000, 19000), (19000, 20000), (20000, 21000)]:
    print(f"  {lo/1000:.0f}-{hi/1000:.0f} kHz avg {band(lo, hi):.1f} dB")
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(freqs / 1000, avg); ax.set_xlabel("kHz"); ax.set_ylabel("dB"); ax.set_ylim(-110, 2); ax.grid(alpha=.3)
ax.set_title("平均频谱（看高频在哪截止）")
fig.tight_layout(); fig.savefig(out + "/avg_spectrum.png", dpi=90); plt.close(fig)

# 3) zoom: 30 s window, 8–24 kHz, finer resolution
t0 = int(np.argmax(np.convolve(S.sum(0), np.ones(200), "same")) * 1024 / sr)
t0 = max(0, min(t0 - 15, len(y) / sr - 30))
seg = y[int(t0 * sr): int((t0 + 30) * sr)]
Sz = librosa.amplitude_to_db(np.abs(librosa.stft(seg, n_fft=2048, hop_length=256)), ref=np.max)
fig, ax = plt.subplots(figsize=(14, 6))
librosa.display.specshow(Sz, sr=sr, hop_length=256, x_axis="time", y_axis="linear", ax=ax, vmin=-100, cmap="magma")
ax.set_ylim(8000, 24000); ax.set_title(f"高频细节 {t0:.0f}s 起 30 秒 (8–24 kHz)")
fig.tight_layout(); fig.savefig(out + "/spec_hf_zoom.png", dpi=90); plt.close(fig)
print("zoom start", t0)
