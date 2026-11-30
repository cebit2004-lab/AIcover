"""Per-song vocal metrics + cross-song timbre + copy-paste (identical repeat) detection.
usage: multi.py OUTDIR name=path/to/vocals.wav ...
"""
import sys, json, numpy as np, librosa, scipy.signal as ss
out = sys.argv[1]
songs = [a.split("=", 1) for a in sys.argv[2:]]
SR = 22050

def pitch_metrics(v):
    hop = 128; fps = SR / hop
    f0, vf, vp = librosa.pyin(v, fmin=100, fmax=1100, sr=SR, frame_length=2048, hop_length=hop,
                              resolution=0.01, n_thresholds=100)
    ok = vf & np.isfinite(f0) & (np.nan_to_num(f0) > 106)
    midi = np.where(ok, librosa.hz_to_midi(np.where(ok, f0, 1.0)), np.nan)
    dev = (midi[ok] - np.round(midi[ok])) * 100
    off = np.angle(np.mean(np.exp(2j * np.pi * dev / 100))) / (2 * np.pi) * 100
    dev = ((dev - off + 50) % 100) - 50
    notes, s = [], None
    for i in range(1, len(ok)):
        if ok[i] and s is None: s = i
        elif s is not None and (not ok[i] or abs(midi[i] - midi[i - 1]) > 0.6):
            if i - s >= 0.4 * fps: notes.append((s, i))
            s = i if ok[i] else None
    wob, vr, ve, hv, flat = [], [], [], [], []
    for a, b in notes:
        core = midi[a:b][int((b - a) * .25): int((b - a) * .9)] * 100
        if len(core) < .25 * fps: continue
        x = np.arange(len(core)); r = core - np.polyval(np.polyfit(x, core, 2), x)
        wob.append(np.std(r))
        sp = np.abs(np.fft.rfft(r * np.hanning(len(r)), n=8192)); fr = np.fft.rfftfreq(8192, 1 / fps)
        band = (fr > 3.5) & (fr < 8.5)
        on = sp[band].max() > 4 * np.median(sp[(fr > .5) & (fr < 25)]) and np.std(r) > 8
        hv.append(on)
        if on: vr.append(fr[band][np.argmax(sp[band])]); ve.append(np.sqrt(2) * np.std(r))
        # longest stretch (>=0.5 s) where pitch stays within ±4 cents of its running median
        w = int(0.5 * fps)
        st = np.array([np.ptp(core[i:i + w]) for i in range(0, len(core) - w + 1, 4)])
        if len(st): flat.append(np.mean(st < 8))
    return dict(voiced_s=float(ok.sum() / fps), within10=float(np.mean(np.abs(dev) < 10)), within25=float(np.mean(np.abs(dev) < 25)),
                notes=len(wob), wobble_med=float(np.median(wob)), vib_pct=float(np.mean(hv)),
                vib_rate=float(np.median(vr)) if vr else None, vib_rate_cv=float(np.std(vr) / np.mean(vr)) if len(vr) > 2 else None,
                vib_ext=float(np.median(ve)) if ve else None, vib_ext_cv=float(np.std(ve) / np.mean(ve)) if len(ve) > 2 else None,
                dead_flat_frac=float(np.mean(flat)) if flat else None)

def timbre(v):
    S = np.abs(librosa.stft(v, n_fft=2048, hop_length=512))
    rms = librosa.feature.rms(S=S)[0]
    sel = rms > np.percentile(rms, 60)
    mf = librosa.feature.mfcc(S=librosa.power_to_db(librosa.feature.melspectrogram(S=S**2, sr=SR, n_mels=64)), n_mfcc=20)[:, sel]
    cen = librosa.feature.spectral_centroid(S=S, sr=SR)[0][sel]
    return mf.mean(1), float(np.median(cen))

def copy_paste(v, win_s=4.0, step_s=1.0, min_lag_s=6.0):
    """For each vocal window find the best waveform match elsewhere in the song (normalized xcorr)."""
    sr = 11025; x = librosa.resample(v, orig_sr=SR, target_sr=sr)
    x = ss.sosfilt(ss.butter(4, 150, "hp", fs=sr, output="sos"), x)
    W, H, L = int(win_s * sr), int(step_s * sr), int(min_lag_s * sr)
    e = np.sqrt(np.convolve(x**2, np.ones(W), "valid"))
    loud = np.percentile(e, 50)
    best = []
    for st in range(0, len(x) - W, H):
        seg = x[st:st + W]
        if np.sqrt(np.sum(seg**2)) < loud: continue
        c = ss.fftconvolve(x, seg[::-1], "valid") / (np.linalg.norm(seg) * e + 1e-9)
        c[max(0, st - L): st + L] = 0
        k = int(np.argmax(c)); best.append((st / sr, k / sr, float(c[k])))
    return best

res = {}
mfccs = {}
for name, path in songs:
    v, _ = librosa.load(path, sr=SR, mono=True)
    pm = pitch_metrics(v)
    mf, cen = timbre(v)
    cp = copy_paste(v)
    sims = np.array([c for _, _, c in cp])
    pm.update(centroid_hz=cen, windows=len(cp), xcorr_max=float(sims.max()), xcorr_p90=float(np.percentile(sims, 90)),
              n_identical=int(np.sum(sims > 0.9)), n_very_similar=int(np.sum(sims > 0.7)),
              top_pairs=[(round(a, 1), round(b, 1), round(c, 3)) for a, b, c in sorted(cp, key=lambda z: -z[2])[:4]])
    res[name] = pm; mfccs[name] = mf
    print(name, json.dumps(pm, ensure_ascii=False), flush=True)

names = list(mfccs)
M = np.array([mfccs[n][1:] for n in names])  # drop c0 (loudness)
Z = (M - M.mean(0)) / (M.std(0) + 1e-9)
D = np.linalg.norm(M[:, None] - M[None], axis=2)
print("\nMFCC timbre distance matrix (lower = more similar voice/production):")
print("          " + " ".join(f"{n[:8]:>9}" for n in names))
for i, n in enumerate(names):
    print(f"{n[:9]:>9} " + " ".join(f"{D[i,j]:9.1f}" for j in range(len(names))))
json.dump(res, open(out + "/multi.json", "w"), ensure_ascii=False, indent=1)
