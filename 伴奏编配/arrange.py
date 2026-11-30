#!/usr/bin/env python3
"""从 chords.txt 生成 ACE Studio 用的伴奏音符（钢琴 / 大提琴 / 小提琴组）。

chords.txt 每行：小节号  段落  和弦（一个或两个，两个表示各占半小节）
改完和弦表后重跑本脚本，再用 push_to_ace.sh 写入工程。
"""
import json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = ['C','C#','D','Eb','E','F','F#','G','Ab','A','Bb','B']
ALIAS = {'Db':1,'D#':3,'Gb':6,'G#':8,'A#':10}
BAR, BEAT = 1920, 480

def parse_chord(s):
    m = re.match(r'^([A-G](?:#|b)?)(m?)$', s)
    if not m: raise ValueError(f'不认识的和弦：{s}（只支持大三/小三，如 D、Bm、F#m）')
    r = NAMES.index(m[1]) if m[1] in NAMES else ALIAS[m[1]]
    return r, m[2] == 'm'

def read_chords(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        line = re.split(r'(?:^|\s)#', line)[0].strip()   # 注释是「空格+#」，F#m 里的 # 不算
        if not line: continue
        bar, sec, *ch = line.split()
        rows.append((int(bar), sec, ch))
    return rows

def place(pc, lo):          # 把音级放到 >= lo 的最低位置
    n = lo + (pc - lo) % 12
    return n

def build(rows):
    piano, cello, vln = [], [], []
    for bar, sec, chs in rows:
        if sec in ('rest',): continue
        t0 = (bar - 1) * BAR
        seg = BAR // len(chs)
        for k, c in enumerate(chs):
            r, minor = parse_chord(c)
            s = t0 + k * seg
            third = 3 if minor else 4
            root = place(r, 38)                       # D2–C#3
            rh = [root+12, root+19, root+24, root+12+12+third]
            if sec in ('intro','verse','interlude','outro','bridge'):
                piano.append(dict(pos=s, dur=seg-20, pitch=root))
                step = BEAT
                pat = [0,1,2,3] if seg == BAR else [0,1]
                if sec == 'intro' or sec == 'interlude': pat = [0,1,2,3][:seg//BEAT]
                for i,p in enumerate(pat):
                    piano.append(dict(pos=s+i*step, dur=min(seg-i*step, 2*BEAT)-20, pitch=rh[p]))
            elif sec in ('chorus','instchorus'):
                piano.append(dict(pos=s, dur=seg-20, pitch=root))
                piano.append(dict(pos=s, dur=seg-20, pitch=root+12))
                pat = [0,1,2,3,2,1,2,3]
                for i in range(seg // (BEAT//2)):
                    piano.append(dict(pos=s+i*BEAT//2, dur=BEAT-20, pitch=rh[pat[i % 8]]))
                cello.append(dict(pos=s, dur=seg-30, pitch=root))
                if sec == 'instchorus' or bar >= 62:
                    top = place((r+third) % 12, 62); fifth = place((r+7) % 12, 62)
                    for p in sorted({top, fifth}):
                        vln.append(dict(pos=s, dur=seg-30, pitch=p))
            elif sec == 'end':
                piano.append(dict(pos=s, dur=seg*3, pitch=root))
                for i,p in enumerate(rh):
                    piano.append(dict(pos=s+i*120, dur=seg*3-i*120, pitch=p))
                break
    return dict(piano=piano, cello=cello, violins=vln)

if __name__ == '__main__':
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'JMQ' / 'chords.txt'
    parts = build(read_chords(src))
    out = src.parent / 'parts.json'
    json.dump(parts, open(out, 'w'))
    print(out, {k: len(v) for k, v in parts.items()})
