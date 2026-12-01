#!/usr/bin/env python3
"""Day 1《願愛無憂》抖音用 1 分钟片段：主歌 1 + 副歌 1。

从全曲混音（Elirah + 木吉他，简洁结尾版）里截 27.6–88.6 秒：
  - 人声 29.3 秒开始、85.6 秒结束；前面留 1.7 秒吉他引入，后面让吉他余音响约 3 秒
  - 开头 0.6 秒淡入，结尾 2.5 秒淡出
  - 响度拉到 -14 LUFS（抖音），真峰值 ≤ -1 dBTP

用法：.venv/bin/python -I 抖音/Day01_願愛無憂/clip.py
输出：ACE导出/Day01_願愛無憂/Day01_願愛無憂_1分钟.wav / .mp3
"""
import subprocess
from pathlib import Path
import numpy as np, soundfile as sf, pyloudnorm as pyln, librosa
from pedalboard import Pedalboard, Limiter

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "ACE导出" / "願愛無憂" / "照谱AB" / "混音_Elirah_简洁结尾.wav"
OUT = ROOT / "ACE导出" / "Day01_願愛無憂" / "Day01_願愛無憂_1分钟.wav"
START, END = 27.6, 88.6
FADE_IN, FADE_OUT = 0.6, 2.5
LUFS = -14.0

x, sr = sf.read(SRC, always_2d=True)
y = x[int(START * sr):int(END * sr)].copy()
y[:int(FADE_IN * sr)] *= np.linspace(0, 1, int(FADE_IN * sr))[:, None]
y[-int(FADE_OUT * sr):] *= np.linspace(1, 0, int(FADE_OUT * sr))[:, None]

M = pyln.Meter(sr)
def to(a, lufs): return a * 10 ** ((lufs - M.integrated_loudness(a)) / 20)
def true_peak(a): return 20 * np.log10(np.abs(librosa.resample(a.T, orig_sr=sr, target_sr=sr * 4)).max())

y = to(y, LUFS)
th = -1.5
while true_peak(y) > -1.0 and th > -12:       # 拉响以后峰值超了才限幅，限完再回到 -14
    y = to(Pedalboard([Limiter(threshold_db=th, release_ms=80)])(y.T.astype(np.float32), sr).T, LUFS)
    th -= 1.0

OUT.parent.mkdir(parents=True, exist_ok=True)
sf.write(OUT, y, sr, subtype="PCM_24")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(OUT), "-b:a", "256k", str(OUT.with_suffix(".mp3"))], check=True)
print(f"{OUT.name}：{len(y) / sr:.1f} 秒，{M.integrated_loudness(y):.1f} LUFS，真峰值 {true_peak(y):.1f} dBTP")
