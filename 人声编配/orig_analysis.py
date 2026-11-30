"""原唱干声分析：逐帧音高 (pyin) 和音节凹点（响度低谷），供填词和画音高线用。

用法：.venv/bin/python 人声编配/orig_analysis.py 人声分离/<歌>/新分离/3_主唱_干声.wav 人声编配/<歌>/orig_f0.npz
"""
import sys, numpy as np, librosa, scipy.signal as ss
src, out = sys.argv[1], sys.argv[2]
sr = 22050; hop = 110                      # 5 ms
y, _ = librosa.load(src, sr=sr, mono=True)
db = ss.savgol_filter(20*np.log10(librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]+1e-6), 9, 2)
pk, pr = ss.find_peaks(-db, prominence=3, distance=int(0.12*sr/hop))
f0, vf, vp = librosa.pyin(y, fmin=80, fmax=500, sr=sr, frame_length=2048, hop_length=hop)
np.savez(out, t=np.arange(len(f0))*hop/sr, f0=f0, vf=vf, vp=vp, dip_t=pk*hop/sr, dip_d=pr['prominences'])
print('音节凹点', len(pk), '帧', len(f0), '→', out)
