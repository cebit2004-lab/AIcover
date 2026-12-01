#!/usr/bin/env python3
"""把 ACE 导出的三条单轨混成试听版（-14 LUFS，抖音的响度）。

用法：.venv/bin/python 抖音/Day01_ScarboroughFair/mix.py
输入：ACE导出/Day01_ScarboroughFair/stem_*.wav（export audio --scope all-tracks 导出）
输出：ACE导出/Day01_ScarboroughFair/Day01_ScarboroughFair_试听.wav / .mp3

- 人声居中，吉他稍偏左，长笛稍偏右
- 吉他比人声低约 6 LU；长笛只在前奏/间奏/尾奏出现，比人声低约 2 LU
- 只加"小房间"混响（不插电的真实感），不用大厅
"""
import subprocess
from pathlib import Path
import numpy as np, soundfile as sf, pyloudnorm as pyln
from pedalboard import Pedalboard, HighpassFilter, Compressor, Reverb, Limiter

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / "ACE导出" / "Day01_ScarboroughFair"
STEMS = {"vocal": "stem_Emma.wav", "guitar": "stem_木吉他_AGML.wav", "lead": "stem_长笛.wav"}
TARGET = {"vocal": -18.0, "guitar": -24.0, "lead": -20.0}      # 各轨在自己发声段落里的响度
PAN = {"vocal": 0.0, "guitar": -0.18, "lead": 0.22}
FX = {
    "vocal":  Pedalboard([HighpassFilter(90), Compressor(threshold_db=-20, ratio=2.5, attack_ms=8, release_ms=120),
                          Reverb(room_size=0.18, damping=0.6, wet_level=0.09, dry_level=1.0, width=0.6)]),
    "guitar": Pedalboard([HighpassFilter(70), Reverb(room_size=0.22, damping=0.5, wet_level=0.12, dry_level=1.0, width=0.9)]),
    "lead":   Pedalboard([HighpassFilter(200), Reverb(room_size=0.25, damping=0.5, wet_level=0.14, dry_level=1.0, width=0.8)]),
}

def active_loudness(x, sr, meter):
    """只量有声音的部分（长笛大半时间是静音，整体量会偏低）。"""
    win = int(0.4 * sr)
    m = x.mean(1)
    keep = [x[i:i + win] for i in range(0, len(m) - win, win) if np.sqrt((m[i:i + win] ** 2).mean()) > 10 ** (-50 / 20)]
    return meter.integrated_loudness(np.concatenate(keep))

mix, sr0 = None, None
for k, f in STEMS.items():
    x, sr = sf.read(O / f, always_2d=True)
    sr0 = sr0 or sr
    meter = pyln.Meter(sr)
    x = x * 10 ** ((TARGET[k] - active_loudness(x, sr, meter)) / 20)
    x = FX[k](x.T.astype(np.float32), sr).T
    mono = x.mean(1)
    l, r = np.cos((PAN[k] + 1) * np.pi / 4), np.sin((PAN[k] + 1) * np.pi / 4)
    x = np.stack([mono * l * np.sqrt(2) * 0.5 + x[:, 0] * 0.5, mono * r * np.sqrt(2) * 0.5 + x[:, 1] * 0.5], 1)
    mix = x if mix is None else mix[:len(x)] + x[:len(mix)]

meter = pyln.Meter(sr0)
mix = mix * 10 ** ((-14.0 - meter.integrated_loudness(mix)) / 20)
mix = Pedalboard([Limiter(threshold_db=-3.0, release_ms=150)])(mix.T.astype(np.float32), sr0).T
# JUCE 的 Limiter 会把输出拉到 0 dBFS，这里再回到 -14 LUFS，峰值不超过 -1 dBFS
mix = mix * 10 ** ((-14.0 - meter.integrated_loudness(mix)) / 20)
mix = mix * min(1.0, 10 ** (-1 / 20) / np.abs(mix).max())
# 末尾去掉多余静音，留 1.5 秒
m = np.abs(mix).max(1); last = np.nonzero(m > 1e-4)[0][-1]
mix = mix[:min(len(mix), last + int(1.5 * sr0))]
fade = int(1.0 * sr0); mix[-fade:] *= np.linspace(1, 0, fade)[:, None]

wav = O / "Day01_ScarboroughFair_试听.wav"
sf.write(wav, mix, sr0, subtype="PCM_24")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav), "-b:a", "256k", str(wav.with_suffix(".mp3"))], check=True)
print(f"{wav.name}：{len(mix) / sr0:.1f} 秒，{meter.integrated_loudness(mix):.1f} LUFS，峰值 {20 * np.log10(np.abs(mix).max()):.1f} dBFS")
