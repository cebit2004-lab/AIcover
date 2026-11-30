#!/usr/bin/env python3
"""从 chords.txt 生成民谣木吉他声部：安静段落指弹，副歌扫弦。

输出写进 parts.json 的 "guitar" 键（不动其他声部）：
    .venv/bin/python 伴奏编配/arrange_guitar.py [chords.txt]
"""
import json, sys
from pathlib import Path
from arrange import read_chords, parse_chord, BAR, BEAT

HERE = Path(__file__).resolve().parent
E8 = BEAT // 2  # 八分音符

# 开放把位常用指法（MIDI 音高，从低音弦到高音弦）。标准调弦 E2 A2 D3 G3 B3 E4。
SHAPES = {
    (2, False): [50, 57, 62, 66],            # D   xx0232
    (9, False): [45, 52, 57, 61, 64],        # A   x02220
    (11, True): [47, 54, 59, 62, 66],        # Bm  x24432
    (7, False): [43, 47, 50, 55, 59, 67],    # G   320003
    (6, True): [42, 49, 54, 57, 61, 66],     # F#m 244222
    (4, True): [40, 47, 52, 55, 59, 64],     # Em  022000
    (4, False): [40, 47, 52, 56, 59, 64],    # E   022100
    (5, False): [41, 48, 53, 57, 60, 65],    # F   133211
    (0, False): [48, 52, 55, 60, 64],        # C   x32010
    (1, True): [49, 56, 61, 64, 68],         # C#m x46654
}
# 交替低音：每个和弦的第二个低音（通常是五音，低一根弦）
ALT_BASS = {(2, False): 45, (9, False): 40, (11, True): 42, (7, False): 50,
            (6, True): 49, (4, True): 47, (4, False): 47, (5, False): 48,
            (0, False): 43, (1, True): 44}


def shape(r, minor):
    if (r, minor) in SHAPES:
        return SHAPES[(r, minor)]
    root = 40 + (r - 40) % 12          # 兜底：根音放在最低的 E2–D#3，叠三和弦
    third = 3 if minor else 4
    return [root, root + 7, root + 12, root + 12 + third, root + 19]


def fingerpick(s, seg, r, minor, sparse):
    sh = shape(r, minor)
    bass, alt = sh[0], ALT_BASS.get((r, minor), sh[1])
    top = sh[-3:]                       # 高音三根弦
    out = []
    # 每拍两个八分：低音 + 高音弦交替。sparse（前奏/间奏）每拍只弹一个音。
    beats = seg // BEAT
    for b in range(beats):
        t = s + b * BEAT
        low = bass if b % 2 == 0 else alt
        out.append(dict(pos=t, dur=min(2 * BEAT, s + seg - t) - 10, pitch=low, vel=62))
        if sparse and b % 2 == 1:
            continue
        hi = top[(b * 2) % 3]
        out.append(dict(pos=t + E8, dur=min(3 * E8, s + seg - t - E8) - 10, pitch=hi, vel=50))
        if not sparse:
            out.append(dict(pos=t + E8, dur=min(3 * E8, s + seg - t - E8) - 10, pitch=top[(b * 2 + 1) % 3], vel=46))
    return out


# 民谣扫弦：下 下上 上下上（八分音符位置 0, 2,3, 5,6,7）
STRUM = [(0, 'D', 70), (2, 'D', 60), (3, 'U', 48), (5, 'U', 50), (6, 'D', 60), (7, 'U', 46)]


def strum(s, seg, r, minor):
    sh = shape(r, minor)
    out = []
    for slot, d, vel in STRUM:
        t = s + slot * E8
        if t >= s + seg:
            break
        notes = sh if d == 'D' else sh[-3:][::-1]   # 上扫只扫高音三根弦，从高到低
        for k, p in enumerate(notes):
            on = t + k * 12                          # 每根弦错开 12 tick
            out.append(dict(pos=on, dur=max(60, s + seg - on - 10), pitch=p,
                            vel=max(30, vel - (0 if d == 'D' else 4) - (k if d == 'D' else 0))))
    return out


def build(rows):
    notes = []
    for bar, sec, chs in rows:
        if sec == 'rest':
            continue
        t0 = (bar - 1) * BAR
        seg = BAR // len(chs)
        for k, c in enumerate(chs):
            r, minor = parse_chord(c)
            s = t0 + k * seg
            if sec in ('chorus', 'instchorus'):
                notes += strum(s, seg, r, minor)
            elif sec == 'end':
                sh = shape(r, minor)
                notes += [dict(pos=s + i * 40, dur=3 * BAR - i * 40, pitch=p, vel=55) for i, p in enumerate(sh)]
            else:
                notes += fingerpick(s, seg, r, minor, sparse=sec in ('intro', 'interlude', 'outro'))
    # 同一时刻同一音高只留一个
    seen, uniq = set(), []
    for n in sorted(notes, key=lambda n: (n['pos'], n['pitch'])):
        key = (n['pos'], n['pitch'])
        if key not in seen:
            seen.add(key); uniq.append(n)
    return uniq


if __name__ == '__main__':
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'JMQ' / 'chords.txt'
    out = src.parent / 'parts.json'
    parts = json.load(open(out)) if out.exists() else {}
    parts['guitar'] = build(read_chords(src))
    json.dump(parts, open(out, 'w'))
    print(out, '吉他', len(parts['guitar']), '个音')
