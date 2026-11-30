"""导出给 Logic Pro / GarageBand 用的工程素材：带逐拍速度图的 MIDI + 对齐好的音频。

用法:
  venv/bin/python 钢琴改编/logic_export.py analysis.json chords.txt 钢琴.mid 输出目录 [音频.wav ...]

MIDI（format 1）里有：
  - 速度图：每一拍一个速度事件，Logic 的小节线和原曲的拍子完全重合
  - 段落标记（Marker）：verse / pre / chorus ...，导入后出现在标记轨
  - 轨道 Piano（代码编好的钢琴）、Chords（每个和弦一个柱式和弦，供参考或拖到和弦轨道识别）、
    Bass（和弦根音/低音，长音）
第 1 小节是前奏引入（原曲第一拍之前的部分），原曲第 0 小节 = Logic 第 2 小节。
音频不改时间，只转成 24-bit WAV 复制过来，在 Logic 里全部从 1 1 1 1 开始放就对齐。
"""
import sys, json, re
from pathlib import Path
import numpy as np, mido, pretty_midi, soundfile as sf

ana_path, chords_path, piano_path, outdir = sys.argv[1:5]
audio = [Path(a) for a in sys.argv[5:]]
outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
ana = json.load(open(ana_path))
bars = ana["bars"]
TPB = 480

# ---------- beat grid (seconds) ----------
bt = [x for b in bars for x in b["beats"]]
med = float(np.median(np.diff(bt)))
t0 = bars[0]["start"]
lead = [t0 * k / 4 for k in range(4)]                     # 引入小节：4 拍铺满原曲第一拍之前
grid = lead + bt
end_needed = max(ana["duration"], pretty_midi.PrettyMIDI(piano_path).get_end_time()) + 8
while grid[-1] < end_needed: grid.append(grid[-1] + med)
while (len(grid) - 1) % 4: grid.append(grid[-1] + med)      # 结尾补满整小节
grid = np.array(grid)
gticks = np.arange(len(grid)) * TPB
def tick(t): return int(round(float(np.interp(t, grid, gticks))))

# ---------- chords (同 piano_arrange.py 的格式) ----------
PC = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6,
      "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}
QUAL = {"": [0, 4, 7], "m": [0, 3, 7], "7": [0, 4, 7, 10], "m7": [0, 3, 7, 10], "maj7": [0, 4, 7, 11],
        "sus4": [0, 5, 7], "dim": [0, 3, 6], "add9": [0, 4, 7, 14]}
def parse(sym):
    m = re.match(r"^([A-G][#b]?)(maj7|m7|sus4|add9|dim|m|7)?(?:/([A-G][#b]?))?$", sym)
    if not m: raise ValueError(f"看不懂的和弦: {sym}")
    r = PC[m.group(1)]
    return dict(sym=sym, root=r, iv=QUAL[m.group(2) or ""], bass=PC[m.group(3)] if m.group(3) else r)
rows = {}
for line in open(chords_path, encoding="utf-8"):
    line = line.split("#")[0].strip()
    if line:
        p = line.split(); rows[int(p[0])] = (p[1], [parse(s) for s in p[2:]])

# 和弦段，按拍号（整数拍）定位：原曲第 bi 小节 = 网格第 4 + 4*bi 拍
segs = []
for bi, (sec, chs) in sorted(rows.items()):
    split = {1: [4], 2: [2, 2], 3: [2, 1, 1], 4: [1, 1, 1, 1]}[len(chs)]
    b = 4 + 4 * bi
    for ch, nb in zip(chs, split):
        segs.append((b, b + nb, sec, ch)); b += nb

# ---------- tracks ----------
def track(name, ch=None, program=0):
    tr = mido.MidiTrack(); tr.append(mido.MetaMessage("track_name", name=name, time=0))
    if ch is not None: tr.append(mido.Message("program_change", channel=ch, program=program, time=0))
    return tr
def finish(tr, events):
    """events: (abs_tick, order, msg)；order 保证同一时刻先关后开。"""
    now = 0
    for t, _, msg in sorted(events, key=lambda e: (e[0], e[1])):
        tr.append(msg.copy(time=t - now)); now = t
    tr.append(mido.MetaMessage("end_of_track", time=0)); return tr

# 0: 速度图 + 拍号 + 段落标记
ev = [(0, 0, mido.MetaMessage("time_signature", numerator=4, denominator=4))]
for k in range(len(grid) - 1):
    ev.append((k * TPB, 1, mido.MetaMessage("set_tempo", tempo=int(round((grid[k + 1] - grid[k]) * 1e6)))))
ev.append((0, 2, mido.MetaMessage("marker", text="intro")))
prev = None
for b, _, sec, _ in segs:
    if sec != prev: ev.append((b * TPB, 2, mido.MetaMessage("marker", text=sec))); prev = sec
meta = finish(track("Tempo Map"), ev)

# 1: Piano（把渲染用的 MIDI 从秒换算到新的拍网格上）
pm = pretty_midi.PrettyMIDI(piano_path)
ev = []
for n in pm.instruments[0].notes:
    a, e = tick(n.start), max(tick(n.end), tick(n.start) + 10)
    ev += [(a, 1, mido.Message("note_on", channel=0, note=n.pitch, velocity=n.velocity)),
           (e, 0, mido.Message("note_off", channel=0, note=n.pitch, velocity=0))]
for c in pm.instruments[0].control_changes:
    ev.append((tick(c.time), 0, mido.Message("control_change", channel=0, control=c.number, value=c.value)))
piano = finish(track("Piano", 0, 0), ev)

# 2: Chords（中音区柱式和弦）  3: Bass（低音长音）
ev_c, ev_b = [], []
for b, e, _, ch in segs:
    a, z = b * TPB, e * TPB - 20
    r = 48 + ch["root"]; r += 12 if r < 55 else 0              # 根音放在 G3–F#4
    notes = [r + i for i in ch["iv"]]
    for p in notes:
        ev_c += [(a, 1, mido.Message("note_on", channel=1, note=p, velocity=60)),
                 (z, 0, mido.Message("note_off", channel=1, note=p, velocity=0))]
    bass = 36 + ch["bass"] if ch["bass"] <= 7 else 24 + ch["bass"]   # E1..G2
    ev_b += [(a, 1, mido.Message("note_on", channel=2, note=bass, velocity=70)),
             (z, 0, mido.Message("note_off", channel=2, note=bass, velocity=0))]
chords = finish(track("Chords", 1, 0), ev_c)
bass = finish(track("Bass", 2, 32), ev_b)

mid = mido.MidiFile(type=1, ticks_per_beat=TPB)
mid.tracks += [meta, piano, chords, bass]
name = Path(piano_path).stem.replace("_钢琴", "")
mid_path = outdir / f"{name}_Logic.mid"
mid.save(mid_path)
print(f"写出 {mid_path}: {len(grid) // 4} 小节, 速度 {60 / np.diff(grid).max():.1f}–{60 / np.diff(grid[4:]).min():.1f} BPM"
      f"（引入小节 {240 / t0:.1f} BPM）, 和弦 {len(segs)} 个")

# ---------- audio: 原样转 24-bit ----------
adir = outdir / "音频"; adir.mkdir(exist_ok=True)
for a in audio:
    x, sr = sf.read(a, dtype="float32")
    dst = adir / (a.stem + ".wav")
    sf.write(dst, x, sr, subtype="PCM_24"); print(f"音频 {dst.name}: {len(x) / sr:.1f}s, {sr} Hz")
