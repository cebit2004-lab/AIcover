"""把钢琴 MIDI 渲染成音频，加效果，再和人声合成试听版。

用法:
  venv/bin/python 钢琴改编/render_mix.py 钢琴.mid 输出目录 [人声.wav] [对齐参考伴奏.wav] [试听版文件名]

人声可以是 3_主唱_干声.wav，也可以是 1_人声.wav（带原曲混响和和声）。
文件名里没有"干声"时，只加很轻的混响，避免和原有混响叠在一起发糊。

输出:
  钢琴伴奏.wav   渲染 + 均衡 + 混响后的纯钢琴（-16 LUFS）
  试听版.wav     钢琴 + 人声（人声压缩、混响后叠上去），-14 LUFS，峰值不超过 -1 dBTP
如果给了对齐参考伴奏（原曲的 1_伴奏.wav），会检查钢琴和原曲的节拍有没有错开。
"""
import sys, subprocess, numpy as np, soundfile as sf, librosa, pyloudnorm as pyln
from pathlib import Path
from pedalboard import (Pedalboard, Reverb, Compressor, HighpassFilter, LowShelfFilter,
                        HighShelfFilter, PeakFilter, Limiter, Gain)

ROOT = Path(__file__).resolve().parent.parent
SF2 = ROOT / "音色/SalamanderGrandPiano-SF2-V3+20200602/SalamanderGrandPiano-V3+20200602.sf2"
SR = 44100

midi, outdir = Path(sys.argv[1]), Path(sys.argv[2])
vocal = Path(sys.argv[3]) if len(sys.argv) > 3 else None
ref = Path(sys.argv[4]) if len(sys.argv) > 4 else None
mix_name = sys.argv[5] if len(sys.argv) > 5 else "试听版.wav"
outdir.mkdir(parents=True, exist_ok=True)
meter = pyln.Meter(SR)

def lufs(x): return meter.integrated_loudness(x.T)              # x: (声道, 采样)
def to_lufs(x, target): return x * 10 ** ((target - lufs(x)) / 20)

def onset_offset_ms(a_path_or_arr, b_path):
    """a 相对 b 的时间偏移（正数 = a 晚）。"""
    a = a_path_or_arr if isinstance(a_path_or_arr, np.ndarray) else librosa.load(a_path_or_arr, sr=22050, mono=True)[0]
    b, _ = librosa.load(b_path, sr=22050, mono=True)
    oa = librosa.onset.onset_strength(y=a, sr=22050, hop_length=128)
    ob = librosa.onset.onset_strength(y=b, sr=22050, hop_length=128)
    n = min(len(oa), len(ob)); oa, ob = oa[:n] - oa[:n].mean(), ob[:n] - ob[:n].mean()
    lags = np.arange(-60, 61)                                   # ±350 ms
    cc = [np.dot(oa[max(0, l):n + min(0, l)], ob[max(0, -l):n - max(0, l)]) for l in lags]
    return lags[int(np.argmax(cc))] * 128 / 22050 * 1000

# 1) render (FluidSynth 自带混响/合唱关掉，后面用 pedalboard 加)
raw = outdir / "_piano_raw.wav"
def render(cents=0.0):
    """渲染；cents != 0 时在 MIDI 开头加整体弯音（弯音范围默认 ±2 半音）。"""
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(str(midi))
    if cents:
        for ins in pm.instruments:
            ins.pitch_bends.insert(0, pretty_midi.PitchBend(int(round(8192 * cents / 200)), 0.0))
    tmp = outdir / "_tuned.mid"; pm.write(str(tmp))
    subprocess.run(["fluidsynth", "-ni", "-q", "-R", "0", "-C", "0", "-g", "0.5", "-r", str(SR),
                    "-F", str(raw), str(SF2), str(tmp)], check=True)
    tmp.unlink()
    x, _ = sf.read(raw, dtype="float32"); return x.T          # (2, n)

def tuning_diff_cents(x, ref_path):
    """钢琴相对原曲伴奏的音高差（正数 = 钢琴偏高），10 音分精度频谱互相关 + 抛物线插值。"""
    def avgspec(y):
        y = librosa.effects.harmonic(y)
        C = np.abs(librosa.cqt(y, sr=22050, hop_length=1024, fmin=librosa.note_to_hz("C2"), n_bins=600, bins_per_octave=120))
        s = np.log1p(C.mean(1) * 100); return s - np.convolve(s, np.ones(15) / 15, "same")
    a = avgspec(librosa.resample(x.mean(0), orig_sr=SR, target_sr=22050))
    b = avgspec(librosa.load(ref_path, sr=22050, mono=True)[0])
    lags = np.arange(-6, 7)
    cc = np.array([np.dot(a[max(0, l):len(a) + min(0, l)], b[max(0, -l):len(b) - max(0, l)]) for l in lags])
    k = int(np.argmax(cc)); frac = 0.0
    if 0 < k < len(cc) - 1:
        frac = 0.5 * (cc[k - 1] - cc[k + 1]) / (cc[k - 1] - 2 * cc[k] + cc[k + 1])
    return float((lags[k] + frac) * 10)

p = render()
print(f"渲染完成: {p.shape[1]/SR:.1f}s, 峰值 {20*np.log10(np.abs(p).max()+1e-9):.1f} dBFS")
if ref is not None:
    d = tuning_diff_cents(p, ref)
    print(f"调音检查: 钢琴相对原曲 {d:+.0f} 音分", end="")
    if abs(d) >= 5:
        p = render(-d)
        print(f" -> 已用弯音修正，复查 {tuning_diff_cents(p, ref):+.0f} 音分")
    else:
        print("（无需修正）")
    sf.write(raw, p.T, SR)                                      # 后面的对齐检查读这个文件

# 2) 对齐检查：钢琴和原曲伴奏的起音包络做互相关
if ref is not None:
    off = onset_offset_ms(str(raw), ref)
    print(f"对齐检查: 钢琴相对原曲伴奏偏移 {off:+.0f} ms", end="")
    if abs(off) > 15:                                           # 超过 15 ms 就整体挪回来
        k = int(round(abs(off) / 1000 * SR))
        p = p[:, k:] if off > 0 else np.concatenate([np.zeros((2, k), np.float32), p], 1)
        after = onset_offset_ms(librosa.resample(p.mean(0), orig_sr=SR, target_sr=22050), ref)
        print(f" -> 已补偿，复查 {after:+.0f} ms")
    else:
        print("（无需补偿）")

# 3) 钢琴：去低频浑浊、高频收一点更温暖、房间混响
piano_fx = Pedalboard([
    HighpassFilter(cutoff_frequency_hz=40),
    PeakFilter(cutoff_frequency_hz=300, gain_db=-2.0, q=0.8),     # 减一点闷
    HighShelfFilter(cutoff_frequency_hz=7000, gain_db=-3.0),       # 深夜感：高频收一点
    Compressor(threshold_db=-24, ratio=2.0, attack_ms=20, release_ms=200),
    Reverb(room_size=0.55, damping=0.6, wet_level=0.22, dry_level=0.85, width=1.0),
])
p = piano_fx(p, SR)
p = to_lufs(p, -16)
sf.write(outdir / "钢琴伴奏.wav", np.clip(p, -1, 1).T, SR)
print(f"钢琴伴奏.wav: {lufs(p):.1f} LUFS")

if vocal is None: raw.unlink(); sys.exit()

# 4) 人声：低切、轻压缩、一点存在感、混响
v, vsr = sf.read(vocal, dtype="float32")
v = v.T if v.ndim == 2 else np.stack([v, v])
if vsr != SR: v = librosa.resample(v, orig_sr=vsr, target_sr=SR)
dry = "干声" in vocal.name
print("人声:", vocal.name, "（干声，正常加混响）" if dry else "（已带混响，只加一点）")
vocal_fx = Pedalboard([
    HighpassFilter(cutoff_frequency_hz=90),
    Compressor(threshold_db=-22, ratio=3.0, attack_ms=8, release_ms=120),
    PeakFilter(cutoff_frequency_hz=3000, gain_db=1.5, q=0.9),      # 咬字清楚一点
    Reverb(room_size=0.6 if dry else 0.45, damping=0.5, wet_level=0.16 if dry else 0.05, dry_level=0.9, width=0.9),
])
v = vocal_fx(v, SR)

# 5) 平衡：人声比钢琴响约 4 LU（人声只在唱的时候响，按演唱段落算）
n = min(p.shape[1], v.shape[1]); p2, v2 = p[:, :n], v[:, :n]
vr = librosa.feature.rms(y=v2.mean(0), frame_length=4096, hop_length=2048)[0]
active = np.repeat(vr > np.percentile(vr, 95) * 0.1, 2048)[:n]
v_l = lufs(v2[:, active]); p_l = lufs(p2[:, active])
v2 = v2 * 10 ** ((p_l + 4 - v_l) / 20)
mix = p2 + v2

# 6) 母带：只做线性增益，不压缩（保留抒情歌的动态）。
#    目标 -14 LUFS，但真峰值不超过 -1 dBTP；两者冲突时取更安全的那个。
def true_peak_db(x):
    from scipy.signal import resample_poly
    return 20 * np.log10(np.abs(resample_poly(x, 4, 1, axis=1)).max() + 1e-12)
g = min(-14 - lufs(mix), -1 - true_peak_db(mix))
mix = mix * 10 ** (g / 20)
sf.write(outdir / mix_name, mix.T, SR, subtype="PCM_24")
print(f"{mix_name}: {lufs(mix):.1f} LUFS, 真峰值 {true_peak_db(mix):.1f} dBTP, 时长 {n/SR:.1f}s"
      + ("" if lufs(mix) > -14.5 else "（为了不削波没推到 -14，动态大的抒情歌正常）"))
raw.unlink()
