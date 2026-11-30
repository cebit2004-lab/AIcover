"""按和弦表 + 拍点生成"深夜抒情"纯钢琴伴奏 MIDI。

用法: venv/bin/python 钢琴改编/piano_arrange.py analysis.json chords.txt 输出.mid [随机种子]

- 时间完全按原曲的实际拍点放音符，所以和原唱/底子天然对齐
- 织体按段落区分：verse/final 稀疏分解和弦，pre 连续八分音符，chorus 加八度低音和柱式和弦，
  inter 高音区分解 + 顶音旋律线，break 单个长和弦，outro 渐弱收尾
- 带延音踏板、力度和时值的轻微随机化（模拟真人）
"""
import sys, json, re, random
import numpy as np, pretty_midi

ana_path, chords_path, out_path = sys.argv[1:4]
random.seed(int(sys.argv[4]) if len(sys.argv) > 4 else 7)
ana = json.load(open(ana_path))
bars = ana["bars"]

# ---------- chord parsing ----------
PC = {"C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6, "Gb": 6,
      "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11}
QUAL = {"": [0, 4, 7], "m": [0, 3, 7], "7": [0, 4, 7, 10], "m7": [0, 3, 7, 10], "maj7": [0, 4, 7, 11],
        "sus4": [0, 5, 7], "dim": [0, 3, 6], "add9": [0, 4, 7, 14]}

def parse(sym):
    m = re.match(r"^([A-G][#b]?)(maj7|m7|sus4|add9|dim|m|7)?(?:/([A-G][#b]?))?$", sym)
    if not m: raise ValueError(f"看不懂的和弦: {sym}")
    root = PC[m.group(1)]; q = m.group(2) or ""
    bass = PC[m.group(3)] if m.group(3) else root
    return dict(sym=sym, root=root, tones=[(root + i) % 12 for i in QUAL[q]], bass=bass)

rows = {}
for line in open(chords_path, encoding="utf-8"):
    line = line.split("#")[0].strip()
    if not line: continue
    parts = line.split()
    rows[int(parts[0])] = (parts[1], [parse(s) for s in parts[2:]])

# ---------- timeline: (start, end, beat_times, section, chord) ----------
med_beat = 60 / ana["bpm"]
segs = []
for bi, b in enumerate(bars):
    if bi not in rows: continue
    sec, chs = rows[bi]
    beats = list(b["beats"])
    while len(beats) < 4: beats.append(beats[-1] + med_beat)      # pad short last bar
    edges = beats + [b["end"] if b["end"] > beats[-1] else beats[-1] + med_beat]
    n = len(chs)
    split = {1: [4], 2: [2, 2], 3: [2, 1, 1], 4: [1, 1, 1, 1]}[n]
    k = 0
    for ch, nb in zip(chs, split):
        segs.append(dict(start=edges[k], end=edges[k + nb], beats=edges[k:k + nb + 1], sec=sec, ch=ch, bar=bi))
        k += nb

# ---------- voicing helpers ----------
def nearest(pc, target):
    """MIDI note with pitch class pc closest to target."""
    base = target - ((target - pc) % 12)
    return base if target - base <= 6 else base + 12

prev_rh = [60, 64, 67]
def rh_voicing(ch, center=66, n=3):
    """Close voicing near the previous one (smooth voice leading)."""
    global prev_rh
    tones = sorted(set(ch["tones"]))[:4]          # 先按音高排序，九音等扩展音才排得进一个八度
    best, best_cost = None, 1e9
    for inv in range(len(tones)):
        order = tones[inv:] + tones[:inv]
        for base in range(center - 10, center + 4):
            notes, cur = [], base - 1
            for pc in order:
                nt = cur + 1 + ((pc - (cur + 1)) % 12)
                notes.append(nt); cur = nt
            notes = notes[:n] if n < len(notes) else notes
            if notes[-1] - notes[0] > 12: continue
            cost = sum(min(abs(a - b) for b in prev_rh) for a in notes) + 0.3 * abs(np.mean(notes) - center)
            if cost < best_cost: best, best_cost = notes, cost
    if best is None:                               # 兜底：最近的密集排列
        best = sorted(nearest(pc, center) for pc in tones)[:n]
    prev_rh = best
    return best

def bass_note(ch, lo=36, hi=50):
    nt = nearest(ch["bass"], 43)
    while nt < lo: nt += 12
    while nt > hi: nt -= 12
    return nt

# ---------- note writing with humanize ----------
pm = pretty_midi.PrettyMIDI(initial_tempo=ana["bpm"])
piano = pretty_midi.Instrument(program=0, name="Piano")
def note(p, t, d, v):
    t = max(0.0, t + random.gauss(0, 0.008))
    v = int(np.clip(v + random.gauss(0, 4), 18, 115))
    piano.notes.append(pretty_midi.Note(velocity=v, pitch=int(p), start=t, end=t + max(0.05, d)))
def pedal(t0, t1):
    piano.control_changes.append(pretty_midi.ControlChange(64, 0, max(0.0, t0 - 0.03)))
    piano.control_changes.append(pretty_midi.ControlChange(64, 100, t0 + 0.04))

# dynamics per section (base velocity)
DYN = dict(verse=44, final=42, pre=52, chorus=62, inter=56, brk=40, outro=46)

for i, s in enumerate(segs):
    t0, t1, ch, sec = s["start"], s["end"], s["ch"], s["sec"]
    beats = s["beats"]; nb = len(beats) - 1
    eighths = [beats[k] + (beats[k + 1] - beats[k]) * h for k in range(nb) for h in (0, 0.5)]
    dur = t1 - t0
    pedal(t0, t1)
    bass = bass_note(ch)
    v0 = DYN.get(sec, 50)

    if sec in ("verse", "final"):
        # 低音 + 稀疏分解：每 2 拍 = 低音、五度、和弦音上行
        note(bass, t0, dur, v0 + 6)
        rh = rh_voicing(ch, center=64)
        pattern = [None, bass + 7 if bass + 7 < rh[0] else bass + 12, rh[0], rh[1]]
        for k, t in enumerate(eighths):
            p = pattern[k % 4] if k % 4 else None
            if p is None: continue
            note(p, t, (t1 - t) , v0 - 6 + (4 if k % 4 == 2 else 0))
        if nb >= 2: note(rh[2], eighths[3] if len(eighths) > 3 else t0, t1 - (eighths[3] if len(eighths) > 3 else t0), v0 - 4)

    elif sec == "pre":
        # 连续八分音符分解，往上推情绪
        note(bass, t0, dur, v0 + 6)
        rh = rh_voicing(ch, center=65)
        seq = [bass + 12, rh[0], rh[1], rh[2], rh[1], rh[0], rh[1], rh[2]]
        for k, t in enumerate(eighths[1:], 1):
            note(seq[k % 8], t, min(1.2, t1 - t), v0 - 4 + (3 if k % 2 == 0 else 0))
        # 段落末尾渐强
        if i + 1 < len(segs) and segs[i + 1]["sec"] == "chorus":
            for n_ in piano.notes[-len(eighths):]: n_.velocity = min(100, n_.velocity + 6)

    elif sec == "chorus":
        # 八度低音 + 柱式和弦（重拍）+ 中间八分音符填充
        note(bass, t0, dur, v0 + 8); note(bass - 12 if bass - 12 >= 28 else bass + 12, t0, dur, v0 + 2)
        rh = rh_voicing(ch, center=68, n=4)
        for k in range(0, nb, 2):
            tb = beats[k]
            for p in rh: note(p, tb, (beats[min(k + 2, nb)] - tb) * 0.95, v0)
        for k, t in enumerate(eighths):
            if k % 2 == 1:
                note(rh[k % len(rh)] - 12 if rh[0] - 12 > bass + 4 else rh[0], t, 0.4, v0 - 14)

    elif sec == "inter":
        # 间奏：高音区分解 + 顶音做一条简单的旋律线
        note(bass, t0, dur, v0 + 4); note(bass + 7 + (12 if bass + 7 < 48 else 0), t0, dur, v0 - 10)
        rh = rh_voicing(ch, center=72)
        top = max(rh) + (0 if max(rh) >= 74 else 12)
        for k, t in enumerate(eighths):
            if k == 0: note(top, t, dur * 0.9, v0 + 6); continue
            note(rh[(k - 1) % 3], t, min(1.0, t1 - t), v0 - 10)

    elif sec == "break":
        rh = rh_voicing(ch, center=67, n=4)
        note(bass, t0, dur, v0 + 4)
        for j, p in enumerate(rh): note(p, t0 + 0.05 * j, dur, v0)      # 轻轻琶音滚奏

    elif sec == "outro":
        last = i == len(segs) - 1
        fade = max(0, 10 - 3 * (s["bar"] - 54))
        note(bass, t0, dur if not last else dur + 4, v0 + fade)
        rh = rh_voicing(ch, center=70)
        if last:
            for j, p in enumerate(sorted(rh + [rh[0] + 12])): note(p, t0 + 0.07 * j, dur + 4, v0 - 4)
        else:
            for k, t in enumerate(eighths[1:], 1):
                note(rh[(k - 1) % 3] + (12 if k % 4 == 3 else 0), t, min(1.2, t1 - t), v0 - 8 + fade // 2)

# lift pedal at the very end
end_t = segs[-1]["end"] + 4
piano.control_changes.append(pretty_midi.ControlChange(64, 0, end_t))
piano.control_changes.sort(key=lambda c: c.time)
pm.instruments.append(piano)
pm.write(out_path)
print(f"写出 {out_path}: {len(piano.notes)} 个音符, {len(segs)} 个和弦段, 结束于 {end_t:.1f}s")
