#!/usr/bin/env python3
"""按和弦表生成民谣木吉他（指弹）MIDI，带原曲逐拍速度图，可直接导入 ACE Studio / Logic。

用法:
  .venv/bin/python 伴奏编配/guitar_mid.py analysis.json chords.txt 输出.mid [随机种子] [变调]

  变调：整体移多少半音，像夹变调夹，指法不变。例如 C 调和弦表 +5 = F 调（男声降 7 半音唱时用）。

  analysis.json / chords.txt 用 钢琴改编/ 那套格式（analyze_song.py 生成，chords.txt 手改）。

- 第 1 小节是引入（原曲第一拍之前），原曲/和弦表第 N 小节 = 工程第 N+2 小节（每小节都是 4 拍时）；
  音频在工程里从 0 秒放下就和 MIDI 对齐（同 logic_export.py）。
- analysis.json 里不是 4 拍的小节（弱起、3 拍小节）照实际拍数写，后面的小节不会错位；
  这时工程小节线会和原曲错开，以速度图为准。
- 为 Ample Guitar M Lite 写：Lite 只有指弹采样，没有扫弦，
  副歌的"扫弦感"用每小节一次的轻滚奏（根音 + 高三弦，每弦错开约 30 ms）模拟。
- 开放把位和弦指法（C 调常用），表里没有的和弦自动按根音 + 三和弦排。
- 段落织体：verse/final 稀疏分解，pre/inter 连续八分，chorus 每小节一次轻滚奏 + 分解（比主歌稍满），break 慢速滚奏长和弦，outro 渐弱。
"""
import sys, json, re, random
import numpy as np, mido

ana_path, chords_path, out_path = sys.argv[1:4]
random.seed(int(sys.argv[4]) if len(sys.argv) > 4 else 11)
CAPO = int(sys.argv[5]) if len(sys.argv) > 5 else 0
ana = json.load(open(ana_path))
bars = ana["bars"]
TPB = 480
E8 = TPB // 2

# ---------- 和弦表 ----------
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
    line = re.split(r"(?:^|\s)#", line)[0].strip()       # 注释是"空格 + #"，F#m 里的 # 不算
    if line:
        p = line.split(); rows[int(p[0])] = (p[1], p[2:])

# ---------- 开放把位指法（MIDI，低音弦 → 高音弦；标准调弦 E2 A2 D3 G3 B3 E4） ----------
SHAPES = {
    "C":     [48, 52, 55, 60, 64],          # x32010
    "C/G":   [43, 48, 52, 55, 60, 64],      # 332010
    "Cmaj7": [48, 52, 55, 59, 64],          # x32000
    "Cadd9": [48, 52, 55, 62, 64],          # x32030
    "Am":    [45, 52, 57, 60, 64],          # x02210
    "Em":    [40, 47, 52, 55, 59, 64],      # 022000
    "Em/G":  [43, 52, 55, 59, 64],          # 3x2000
    "Em7":   [40, 47, 52, 55, 62, 64],      # 022030
    "F":     [41, 48, 53, 57, 60, 65],      # 133211
    "G":     [43, 47, 50, 55, 59, 67],      # 320003
    "G/B":   [47, 50, 55, 59, 67],          # x20003
    "G7":    [43, 47, 50, 55, 59, 65],      # 320001
    "Gsus4": [43, 50, 55, 60, 67],          # 3x0013
    "Dm7":   [50, 57, 60, 65],              # xx0211
    "Dm":    [50, 57, 62, 65],              # xx0231
    "D":     [50, 57, 62, 66],              # xx0232
    "E":     [40, 47, 52, 56, 59, 64],      # 022100
    "A":     [45, 52, 57, 61, 64],          # x02220
    "D/F#":  [42, 50, 57, 62, 66],          # 2x0232
    "Bm":    [47, 54, 59, 62, 66],          # x24432
}
# 交替低音（第二个拇指音）
ALT = {"C": 43, "Cmaj7": 43, "Cadd9": 43, "Am": 40, "Em": 47, "Em7": 47, "F": 48, "G": 50,
       "G7": 50, "Gsus4": 50, "Dm7": 45, "Dm": 45, "D": 45, "E": 47, "A": 40, "D/F#": 45, "Bm": 54}

def shape(sym):
    if sym in SHAPES: return SHAPES[sym]
    c = parse(sym)                                       # 兜底：低音放 E2–D#3，上面叠和弦音
    b = 40 + (c["bass"] - 40) % 12
    tones, cur = [], b + 7
    for iv in sorted(set(i % 12 for i in c["iv"])) * 2:
        n = cur + ((c["root"] + iv - cur) % 12)
        tones.append(n); cur = n + 1
    return [b] + sorted(tones)[:4]

def alt_bass(sym, sh):
    return ALT.get(sym, sh[1] if len(sh) > 4 else sh[0])

# ---------- 写音符（单位：tick；第 bi 小节从第 start_beat[bi] 拍开始） ----------
notes = []                                               # (start, end, pitch, vel)
def put(t, d, p, v):
    t = max(0, int(round(t + random.gauss(0, 5))))       # 时值约 ±10 ms 的人性化
    v = int(np.clip(v + random.gauss(0, 4), 20, 112))
    notes.append((t, t + max(30, int(d)), int(p) + CAPO, v))

DYN = dict(verse=50, final=48, pre=56, chorus=56, inter=56, brk=44, outro=46)
# 每小节 8 个八分音符位置用哪根弦：B=根音 A=交替低音 3/2/1=第三/二/一弦（指法里最高的三根）
PATTERN = {
    "verse": ["B", None, "3", "2", "A", None, "1", "2"],
    "final": ["B", None, "3", "2", "A", None, "1", "2"],
    "pre":   ["B", "3", "2", "1", "A", "3", "2", "1"],
    "inter": ["B", "2", "1", "2", "A", "3", "1", "3"],
    "outro": ["B", None, "3", None, "2", None, "1", None],
    "chorus": ["R", None, "2", "1", "A", "3", "2", None],  # R=轻滚奏（根音 + 高三弦，响 2 拍）；r=高三弦上拨（暂不用）
}

# 每小节从第几拍开始（引入 4 拍 + 前面各小节的实际拍数）
nbeats = [len(b["beats"]) for b in bars]
start_beat = np.cumsum([4] + nbeats)

order = sorted(rows)
for oi, bi in enumerate(order):
    sec, syms = rows[bi]
    nbt = nbeats[bi]
    if nbt == 4:
        split = {1: [4], 2: [2, 2], 3: [2, 1, 1], 4: [1, 1, 1, 1]}[len(syms)]
    else:                                                # 3 拍等非 4 拍小节
        split = [nbt] if len(syms) == 1 else [2] * (len(syms) - 1) + [nbt - 2 * (len(syms) - 1)]
        if min(split) < 1: raise ValueError(f"第 {bi} 小节只有 {nbt} 拍，放不下 {len(syms)} 个和弦")
    bar0 = int(start_beat[bi]) * TPB
    beat_in_bar = 0
    nxt_sec = rows[order[oi + 1]][0] if oi + 1 < len(order) else None
    for sym, nb in zip(syms, split):
        s, e = bar0 + beat_in_bar * TPB, bar0 + (beat_in_bar + nb) * TPB
        sh = shape(sym); top = sh[-3:]; v0 = DYN.get(sec, 52)
        last = oi == len(order) - 1 and sym == syms[-1]
        if sec == "break" or last:                       # 慢速滚奏一个长和弦，一直响
            ring = e - s + (4 * TPB if last else 0)
            for j, p in enumerate(sh): put(s + 45 * j, ring - 45 * j, p, v0 - 2 + (j == len(sh) - 1) * 4)
            beat_in_bar += nb; continue
        if sec == "outro":                               # 尾奏逐小节渐弱
            v0 -= 3 * max(0, bi - min(b for b in rows if rows[b][0] == "outro"))
        pat = PATTERN.get(sec, PATTERN["verse"])
        for k in range(2 * nb):
            slot = (2 * beat_in_bar + k) % 8
            t = s + k * E8
            what = pat[slot]
            if k == 0 and what != "R":                   # 换和弦的第一下：先弹新和弦的根音
                what = "B"
            if what is None: continue
            if what == "B":   put(t, e - t - 10, sh[0], v0 + 6)
            elif what == "A": put(t, e - t - 10, alt_bass(sym, sh), v0 + 2)
            elif what == "R":                            # 下拨滚奏：低音弦到高音弦，每弦约 20 ms
                for j, p in enumerate([sh[0]] + top):    # 4 根弦，每弦约 30 ms，力度递减
                    put(t + 16 * j, min(4 * TPB // 2, e - t) - 16 * j - 10, p, v0 + 2 - 2 * j)
            elif what == "r":                            # 上拨：高三弦，从高到低
                for j, p in enumerate(top[::-1]): put(t + 10 * j, min(3 * E8, e - t - 10 * j - 10), p, v0 - 6)
            else:
                p = top[{"3": 0, "2": 1, "1": 2}[what]]
                put(t, min(4 * E8, e - t - 10), p, v0 - 6 + (3 if slot in (2, 6) else 0))
        # 副歌前一小节渐强
        if sec == "pre" and nxt_sec == "chorus" and beat_in_bar + nb == nbt:
            notes[-2 * nb:] = [(a, b, p, min(100, v + 6)) for a, b, p, v in notes[-2 * nb:]]
        beat_in_bar += nb

# 同一音高的音不重叠（同一根弦先停后弹），同一时刻同一音高只留一个
notes.sort()
clean, last_on = [], {}
for a, b, p, v in notes:
    if p in last_on:
        i = last_on[p]
        if clean[i][0] == a: continue
        if clean[i][1] > a - 5: clean[i] = (clean[i][0], max(clean[i][0] + 30, a - 5), p, clean[i][3])
    last_on[p] = len(clean); clean.append((a, b, p, v))

# ---------- 速度图（同 logic_export.py） ----------
bt = [x for b in bars for x in b["beats"]]
med = float(np.median(np.diff(bt)))
t0 = bars[0]["start"]
grid = [t0 * k / 4 for k in range(4)] + bt
end_beats = max(b for _, b, _, _ in clean) / TPB + 8
while len(grid) - 1 < end_beats or (len(grid) - 1) % 4: grid.append(grid[-1] + med)

def finish(tr, ev):
    now = 0
    for t, _, msg in sorted(ev, key=lambda e: (e[0], e[1])):
        tr.append(msg.copy(time=t - now)); now = t
    tr.append(mido.MetaMessage("end_of_track", time=0)); return tr

ev = [(0, 0, mido.MetaMessage("time_signature", numerator=4, denominator=4))]
ev += [(k * TPB, 1, mido.MetaMessage("set_tempo", tempo=int(round((grid[k + 1] - grid[k]) * 1e6))))
       for k in range(len(grid) - 1)]
meta = mido.MidiTrack([mido.MetaMessage("track_name", name="Tempo Map", time=0)])
gtr = mido.MidiTrack([mido.MetaMessage("track_name", name="Guitar", time=0),
                      mido.Message("program_change", channel=0, program=25, time=0)])
gev = []
for a, b, p, v in clean:
    gev += [(a, 1, mido.Message("note_on", channel=0, note=p, velocity=v)),
            (b, 0, mido.Message("note_off", channel=0, note=p, velocity=0))]
mid = mido.MidiFile(type=1, ticks_per_beat=TPB)
mid.tracks += [finish(meta, ev), finish(gtr, gev)]
mid.save(out_path)
secs = {}
for bi, (sec, _) in rows.items(): secs.setdefault(sec, 0); secs[sec] += 1
print(f"写出 {out_path}: {len(clean)} 个音, {len(grid) // 4} 小节（含引入小节）, 段落 {secs}")
