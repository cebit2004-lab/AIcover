"""照谱版的表情：副歌更实更有劲、主歌更多气声、长音加颤音。在 ACE 自动给的参数上加减，不是画成一条直线。
用法：.venv/bin/python -I 人声编配/tone.py <轨名> [种子=7]
音符取自 人声编配/願愛無憂/score_full_notes.json（score_full.py 生成，主歌音带 score=True）。
副歌：tension +0.15，falsetto −0.20，energy +0.12，dynamic +0.45（偏胸声/有力）
主歌：air +0.18，dynamic −0.25（偏轻/气声）
段落边界用 1 拍渐变，前奏、间奏、尾声不动。长音（≥0.7 秒）加颤音，每个音的速度、深浅、起点都稍有不同。
"""
import json, subprocess, os, sys, time, numpy as np, mido
C = "/Applications/ACE Studio.app/Contents/Helpers/acestudio-cli"; os.environ["ACESTUDIO_CLI_NO_AGENT_HINT"] = "1"
def cli(*a):
    r = subprocess.run([C, *a, "--json"], capture_output=True, text=True)
    if r.returncode: raise SystemExit(f"{a[:3]} 失败: {r.stderr[:400]}")
    return json.loads(r.stdout) if r.stdout.strip() else {}
NAME = sys.argv[1]; rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 7)
WORK = os.environ.get('WORK', '人声编配/願愛無憂')
m = mido.MidiFile('伴奏编配/願愛無憂/願愛無憂_吉他.mid')
tm = []; tick = 0; sec = 0; tempo = 500000
for msg in m.tracks[0]:
    sec += mido.tick2second(msg.time, 480, tempo); tick += msg.time
    if msg.type == 'set_tempo': tm.append((tick, sec, msg.tempo)); tempo = msg.tempo
K = np.array([x[0] for x in tm], float); Sx = np.array([x[1] for x in tm]); TP = np.array([x[2] for x in tm], float)
def t2s(t): i = np.searchsorted(K, t, 'right') - 1; return Sx[i] + (t - K[i]) / 480 * TP[i] / 1e6
N = sorted(json.load(open(f'{WORK}/score_full_notes.json')), key=lambda n: n['s'])
# 段落：主歌 = 照谱的音（两段，中间隔着副歌）；副歌 = 歌词「愿爱无忧」那些音连成的段
def spans(sel, gap=1920):
    out = []
    for n in N:
        if not sel(n): continue
        if out and n['s'] - out[-1][1] < gap: out[-1][1] = n['e']
        else: out.append([n['s'], n['e']])
    return [(a - 240, b + 240) for a, b in out]
VERSE = spans(lambda n: n.get('score'))
CHORUS = spans(lambda n: not n.get('score') and n['l'] in '愿爱无忧-' and n['s'] > VERSE[0][0], gap=3840)
CHORUS = [(a, b) for a, b in CHORUS if b - a > 3840]
print('主歌', [(round(t2s(a), 1), round(t2s(b), 1)) for a, b in VERSE]); print('副歌', [(round(t2s(a), 1), round(t2s(b), 1)) for a, b in CHORUS])
PLAN = {'tension': [(CHORUS, .15)], 'falsetto': [(CHORUS, -.20)], 'energy': [(CHORUS, .12)], 'air': [(VERSE, .18)],
        'dynamic': [(CHORUS, .45), (VERSE, -.25)]}
tr = {t["trackName"]: t for t in cli("track", "list")["tracks"]}[NAME]
t0 = time.time()
while cli("project", "synthesis-status").get("isSynthesizing") and time.time() - t0 < 900: time.sleep(5)
STEP, RAMP = 20, 480
for ci, cl in enumerate(cli("clip", "list", "--track-uuid", tr["trackUuid"])["clips"]):
    cb, ce, cu = cl["clipBegin"], cl["clipEnd"], cl["clipUuid"]
    for P, segs in PLAN.items():
        base = None
        if P != 'dynamic':
            for _ in range(60):                       # ACE 合成完那一段才有自动值：等到音符里都有了再写
                d = cli("vocalparam", "read", "--clip-uuid", cu, "--param", P)
                base = np.array([np.nan if v is None else v for v in next(L for L in d['layers'] if L['layer'] == 'baseline')['points']], float)
                pb = d['posBegin']
                miss = [n for n in N if cb <= n['s'] < ce and np.isnan(base[max(n['s'] - cb - pb, 0):n['e'] - cb - pb]).all()]
                if not miss: break
                print(f'  {P}: 还有 {len(miss)} 个音没有自动值，等合成…（先导出一次这条轨可以让 ACE 合成全曲）'); time.sleep(10)
            else: raise SystemExit(f'{P} 的自动值一直没出来：先用 export_track.py 导出这条轨，再重跑')
        pts = []
        for a, b, delta in sorted((a, b, dl) for sp, dl in segs for a, b in sp):
                a, b = max(a, cb) - cb, min(b, ce) - cb
                if b - a < 2 * RAMP: continue
                if pts: pts.append([pts[-1][0] + 1, None])
                for t in range(a, b, STEP):
                    w = min(1, (t - a) / RAMP, (b - t) / RAMP)
                    if base is None: v = delta * w
                    else:
                        i = min(max(t - pb, 0), len(base) - 1); bv = base[i] if np.isfinite(base[i]) else 0.5
                        v = float(np.clip(bv + delta * w, 0.02, 0.98))
                    pts.append([t, round(v, 4)])
        if not pts: continue
        fn = f'{WORK}/tone_{tr["trackIndex"]}_{cb}_{P}.json'; json.dump(pts, open(fn, 'w'))
        cli("vocalparam", "write", "--clip-uuid", cu, "--param", P, "--layer", "user", "--points", "@" + fn)
        print('片段', ci, P, len(pts), '点')
    # 长音颤音：≥0.7 秒；副歌稍深。起点在音长 40–55% 处，慢慢进来
    notes = cli("clip", "note-content", "--track-index", str(tr["trackIndex"]), "--clip-index", str(ci))['notes']
    nv = 0
    for n in notes:
        s, e = n['pos'] + cb, n['pos'] + n['dur'] + cb
        if t2s(e) - t2s(s) < 0.7: continue
        ch = any(a <= s < b for a, b in CHORUS)
        amp = rng.uniform(.6, .85) if ch else rng.uniform(.45, .7)
        cli("vocalpitch", "set-vibrato", "--note-uuid", n['noteUuid'], "--start-pos", str(int(n['dur'] * rng.uniform(.4, .55))),
            "--frequency", f"{rng.uniform(5.0, 5.8):.2f}", "--amplitude", f"{amp:.2f}", "--attack-ratio", f"{rng.uniform(.35, .5):.2f}",
            "--attack-level", "0.8", "--release-ratio", "0.1", "--release-level", f"{rng.uniform(.6, .9):.2f}")
        nv += 1
    print('片段', ci, '颤音', nv, '个长音')
cli("project", "save")
