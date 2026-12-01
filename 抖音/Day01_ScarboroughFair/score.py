#!/usr/bin/env python3
"""Day 1《Scarborough Fair》不插电：木吉他 + AI 长笛 + AI 女声（ACE 没有口琴，用长笛代替）。

旋律：维基百科 "Scarborough Fair (ballad)" 里的 "Version commonly used today"
（D 多利亚，3/4，公版传统曲），整体升 2 个半音到 E 多利亚，适合女声。
歌词：传统歌词（Kidson 1891 等公版版本）略作删改，不用 Simon & Garfunkel 的 Canticle 段落。

输出（都在本文件夹）：
  vocal.json   人声：每句的音符（tick）+ 歌词
  lead.json    长笛：前奏、间奏、尾奏的旋律
  guitar.mid   木吉他指弹（给 Ample Guitar M Lite），3/4，固定速度

结构（共 64 小节，每小节 3 拍 = 1440 tick）：
  0–3 前奏 | 4–19 第 1 段 | 20–35 第 2 段 | 36–43 间奏 | 44–59 第 3 段（=第 1 段）| 60–63 尾奏

用法：.venv/bin/python 抖音/Day01_ScarboroughFair/score.py
"""
import json, random
from pathlib import Path
import mido

HERE = Path(__file__).parent
TPB = 480
BAR = 3 * TPB
E8, Q, H, DH = TPB // 2, TPB, 2 * TPB, 3 * TPB
BPM = 92
random.seed(7)

# ---------- 旋律（E 多利亚，16 小节；None = 休止） ----------
MELODY = [
    [("E4", H), ("E4", Q)],
    [("B4", E8), ("B4", Q + E8), ("B4", Q)],
    [("F#4", Q + E8), ("G4", E8), ("F#4", Q)],
    [("E4", DH)],
    [(None, Q), ("B4", Q), ("D5", Q)],
    [("E5", H), ("D5", Q)],
    [("B4", Q), ("C#5", Q), ("A4", Q)],
    [("B4", H), ("E5", Q)],
    [("E5", H), ("E5", Q)],
    [("D5", H), ("B4", Q)],
    [("B4", Q), ("A4", Q), ("G4", Q)],
    [("F#4", DH)],
    [("E4", H), ("B4", Q)],
    [("A4", H), ("G4", Q)],
    [("F#4", Q), ("E4", Q), ("D4", Q)],
    [("E4", DH)],
]
# 每句占的音符序号（按旋律里非休止音符计数，共 34 个）
PHRASES = [(0, 9), (9, 17), (17, 26), (26, 34)]

VERSES = [
    ["Are you going to Scarborough Fair",
     "Parsley, sage, rosemary and thyme",
     "Remember me to one who lives there",
     "She once was a true love of mine"],
    ["Tell her to make me a cambric shirt",
     "Parsley, sage, rosemary and thyme",
     "Without any seam or needlework",
     "Then she'll be a true love of mine"],
]

# 和弦（每小节；列表 = 按拍切分，(和弦, 拍数)）
CHORDS = [
    [("Em", 3)], [("Em", 3)], [("Bm", 3)], [("Em", 3)],
    [("Bm", 3)], [("Em", 3)], [("Em", 1), ("A", 2)], [("Em", 3)],
    [("Em", 3)], [("Bm", 3)], [("Em", 3)], [("Bm", 3)],
    [("Em", 3)], [("Bm7", 3)], [("Bm7", 3)], [("Em", 3)],
]

NOTE = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}
def midi(name):
    return 12 * (int(name[-1]) + 1) + NOTE[name[:-1]]

def melody_notes(bar0, bars=range(16)):
    """旋律 → [(start, dur, pitch)]，bar0 = 第 1 小节所在的工程小节。"""
    out = []
    for b in bars:
        t = (bar0 + b) * BAR
        for p, d in MELODY[b]:
            if p: out.append((t, d, midi(p)))
            t += d
    return out

# ---------- 人声 ----------
vocal = []
for vi, bar0 in enumerate([4, 20, 44]):
    notes = melody_notes(bar0)
    lyr = VERSES[0] if vi == 2 else VERSES[vi]
    for pi, (a, b) in enumerate(PHRASES):
        ph = [list(n) for n in notes[a:b]]
        last = vi == 2 and pi == 3
        if not last:                      # 句尾留一个八分音符换气（第 4 小节后面本来就有休止）
            nxt = notes[b][0] if b < len(notes) else (bar0 + 16) * BAR
            if ph[-1][0] + ph[-1][1] > nxt - E8:
                ph[-1][1] = nxt - E8 - ph[-1][0]
        else:
            ph[-1][1] += BAR              # 最后一个字拖到尾奏
        vocal.append(dict(verse=vi + 1, phrase=pi + 1, text=lyr[pi],
                          notes=[dict(pos=s, dur=d, pitch=p) for s, d, p in ph]))
json.dump(vocal, open(HERE / "vocal.json", "w"), ensure_ascii=False, indent=1)

# ---------- 长笛（比人声高八度） ----------
LEAD_UP = 12
lead = []
lead += [(s, d, p + LEAD_UP) for s, d, p in melody_notes(0 - 12, range(12, 16))]   # 前奏：最后一句
inter = melody_notes(36, range(8))                                               # 间奏：前两句
inter = [n for n in inter if n[0] < (36 + 7) * BAR + H]                          # 去掉第 8 小节的弱起
lead += [(s, d, p + LEAD_UP) for s, d, p in inter]
lead += [(s, d, p + LEAD_UP) for s, d, p in melody_notes(60 - 12, range(12, 16))]  # 尾奏：最后一句
lead = [(s, d - 30, p) for s, d, p in lead]                                      # 音与音之间留一点气口
json.dump([dict(pos=s, dur=d, pitch=p) for s, d, p in lead], open(HERE / "lead.json", "w"), indent=1)

# ---------- 木吉他（指弹） ----------
SHAPES = {                       # 低音弦 → 高音弦（标准调弦）
    "Em":  [40, 47, 52, 55, 59, 64],   # 022000
    "Bm":  [47, 54, 59, 62, 66],       # x24432
    "Bm7": [47, 54, 57, 62, 66],       # x24232
    "A":   [45, 52, 57, 61, 64],       # x02220
}
ALT = {"Em": 47, "Bm": 54, "Bm7": 54, "A": 52}
# 每小节 6 个八分音符：B=根音 A=交替低音 3/2/1=最高三根弦
PAT = {
    "intro": ["B", None, "3", "2", "1", "2"],
    "v1":    ["B", None, "3", "2", "1", "2"],
    "v2":    ["B", "3", "2", "1", "2", "3"],
    "inter": ["B", "3", "2", "1", "A", "2"],
    "v3":    ["B", "3", "2", "1", "A", "2"],
    "outro": ["B", None, "3", None, "2", None],
}
VEL = dict(intro=48, v1=46, v2=52, inter=58, v3=55, outro=46)
SECTIONS = [("intro", 0 - 12, range(12, 16)), ("v1", 4, range(16)), ("v2", 20, range(16)),
            ("inter", 36, range(8)), ("v3", 44, range(16)), ("outro", 60 - 12, range(12, 16))]

gnotes = []
def put(t, d, p, v):
    t = max(0, int(round(t + random.gauss(0, 6))))
    v = max(20, min(110, int(v + random.gauss(0, 4))))
    gnotes.append((t, t + max(40, int(d)), p, v))

for sec, bar0, bars in SECTIONS:
    for b in bars:
        t0 = (bar0 + b) * BAR
        last_bar = sec == "outro" and b == 15
        beat = 0
        for sym, nb in CHORDS[b]:
            sh, v0 = SHAPES[sym], VEL[sec]
            s, e = t0 + beat * Q, t0 + (beat + nb) * Q
            if sec == "outro":
                v0 -= 3 * (b - 12)
            if last_bar:                                      # 最后一个和弦：慢速滚奏，长音
                for j, p in enumerate(sh):
                    put(s + 60 * j, 2 * BAR - 60 * j, p, v0 + (4 if j == len(sh) - 1 else 0))
                beat += nb; continue
            for k in range(2 * nb):
                slot = 2 * beat + k
                what = PAT[sec][slot] if k else "B"            # 换和弦的第一下弹根音
                if what is None: continue
                t = s + k * E8
                if what == "B":   put(t, e - t - 10, sh[0], v0 + 6)
                elif what == "A": put(t, e - t - 10, ALT[sym], v0 + 2)
                else:
                    p = sh[-3:][{"3": 0, "2": 1, "1": 2}[what]]
                    put(t, min(3 * E8, e - t - 10), p, v0 - 6 + (3 if slot == 3 else 0))
            beat += nb

mf = mido.MidiFile(ticks_per_beat=TPB)
tr = mido.MidiTrack(); mf.tracks.append(tr)
tr.append(mido.MetaMessage("track_name", name="Guitar", time=0))
tr.append(mido.MetaMessage("time_signature", numerator=3, denominator=4, time=0))
tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(BPM), time=0))
ev = []
for s, e, p, v in gnotes:
    ev += [(s, 1, p, v), (e, 0, p, 0)]
ev.sort(key=lambda x: (x[0], x[1]))
now = 0
for t, on, p, v in ev:
    tr.append(mido.Message("note_on" if on else "note_off", note=p, velocity=v, time=t - now)); now = t
mf.save(HERE / "guitar.mid")

total = 64 * BAR
print(f"人声 {sum(len(x['notes']) for x in vocal)} 个音，{len(vocal)} 句；长笛 {len(lead)} 个音；"
      f"吉他 {len(gnotes)} 个音；全曲 64 小节 ≈ {64 * 3 * 60 / BPM:.0f} 秒（{total} tick）")
