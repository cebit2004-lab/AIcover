import sys, numpy as np, librosa
v, sr = librosa.load(sys.argv[1], sr=22050, mono=True)
H = 256
rms = librosa.amplitude_to_db(librosa.feature.rms(y=v, frame_length=1024, hop_length=H)[0] + 1e-9, ref=1.0)
t = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=H)
peak = np.percentile(rms, 99)
singing = rms > peak - 25
# gaps: runs of non-singing >= 0.45 s that sit between singing
idx = np.where(~singing)[0]
runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
res = []
for r in runs:
    if len(r) == 0 or r[0] == 0 or r[-1] == len(rms) - 1: continue
    dur = (r[-1] - r[0]) * H / sr
    if dur < 0.45 or dur > 4: continue
    # inspect the last 0.6 s before the next phrase, excluding the 0.12 s right before onset (consonants)
    on = t[r[-1]]
    w = (t > max(t[r[0]] + 0.1, on - 0.6)) & (t < on - 0.12)
    if w.sum() < 4: continue
    res.append((t[r[0]], on, rms[w].max() - peak))
res = np.array(res)
lv = res[:, 2]
print(f"inter-phrase gaps checked: {len(lv)}")
print(f"loudest sound in the pre-phrase window, relative to vocal peak: median {np.median(lv):.0f} dB, p25 {np.percentile(lv,25):.0f}, p75 {np.percentile(lv,75):.0f}")
print(f"  audible breath-level (-45..-20 dB): {np.mean((lv>-45)&(lv<=-20))*100:.0f}%   near-silent (< -55 dB): {np.mean(lv<-55)*100:.0f}%   in between: {np.mean((lv>=-55)&(lv<=-45))*100:.0f}%")
for a, b, l in res[:40]: print(f"   gap {a:6.1f}-{b:6.1f}s  max {l:5.0f} dB")
