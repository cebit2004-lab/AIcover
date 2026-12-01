"""照谱版的音准补丁：量 ACE 实际唱出来的音高，只给"唱偏了"的字画一小段音高线，把它钉回谱上的音。
其余的字不画线，表情仍由 ACE 自己处理。
用法：.venv/bin/python -I 人声编配/pin_pitch.py <轨名> <这条轨导出的 wav> [阈值半音=0.35]
音符取自 人声编配/願愛無憂/score_full_notes.json（score_full.py 生成）。
"""
import json, subprocess, os, sys, numpy as np, soundfile as sf, librosa, mido
C = "/Applications/ACE Studio.app/Contents/Helpers/acestudio-cli"; os.environ["ACESTUDIO_CLI_NO_AGENT_HINT"] = "1"
def cli(*a):
    r = subprocess.run([C, *a, "--json"], capture_output=True, text=True)
    if r.returncode: raise SystemExit(f"{a[:3]} 失败: {r.stderr[:400]}")
    return json.loads(r.stdout) if r.stdout.strip() else {}
NAME, WAV = sys.argv[1], sys.argv[2]; THR = float(sys.argv[3]) if len(sys.argv) > 3 else 0.35
WORK = os.environ.get('WORK', '人声编配/願愛無憂')
m = mido.MidiFile('伴奏编配/願愛無憂/願愛無憂_吉他.mid')
tm = []; tick = 0; sec = 0; tempo = 500000
for msg in m.tracks[0]:
    sec += mido.tick2second(msg.time, 480, tempo); tick += msg.time
    if msg.type == 'set_tempo': tm.append((tick, sec, msg.tempo)); tempo = msg.tempo
K = np.array([x[0] for x in tm], float); Sx = np.array([x[1] for x in tm]); TP = np.array([x[2] for x in tm], float)
def t2s(t): i = np.searchsorted(K, t, 'right') - 1; return Sx[i] + (t - K[i]) / 480 * TP[i] / 1e6
# 成品音高（pyin）
v, sr = sf.read(WAV); y = librosa.resample(v.mean(1) if v.ndim > 1 else v, orig_sr=sr, target_sr=22050); HOP = 110 / 22050
f0, vf, _ = librosa.pyin(y, fmin=120, fmax=900, sr=22050, frame_length=2048, hop_length=110)
am = 12 * np.log2(np.where(vf, f0, np.nan) / 440) + 69
def sung(n):
    a = t2s(n['s']); b = t2s(n['e']); a2 = a + 0.3 * (b - a); b2 = a + 0.85 * (b - a)
    x = am[int(a2 / HOP):int(b2 / HOP)]
    return np.nanmedian(x) if np.isfinite(x).sum() >= 3 else np.nan
N = sorted(json.load(open(f'{WORK}/score_full_notes.json')), key=lambda n: n['s'])
bad = []
for k, n in enumerate(N):
    r = sung(n)
    if not np.isfinite(r): continue
    r += 12 * round((n['p'] - r) / 12)
    if abs(r - n['p']) > THR: bad.append((k, r - n['p']))
print(f'唱偏 >{THR} 半音的字：{len(bad)} 个')
# 每次写入会替换首尾锚点之间的整段音高线，所以把以前钉过的字也一起重写，不然会被抹掉
tr0 = {t["trackName"]: t for t in cli("track", "list")["tracks"]}[NAME]
REC = f"{WORK}/pin_{NAME}_字.json"   # 按轨名记，轨道序号会因为增删轨而变
old = set(json.load(open(REC))) if os.path.exists(REC) else set()
new = {k for k, _ in bad}; bad = sorted(set(bad) | {(k, 0.0) for k in old - new})
json.dump(sorted(old | new), open(REC, 'w'))
if old: print(f'连同以前钉过的 {len(old - new)} 个字一起重写')
for k, d in bad:
    if d: print(f"  {t2s(N[k]['s']):6.2f}s {N[k]['l']} 谱 {N[k]['p']}  偏 {d:+.2f}")
# 每个唱偏的字：从前一个音的音高用 40 ms 左右滑进来，之后稳在谱上的音，前后用空点隔开，不影响别的字
tr = {t["trackName"]: t for t in cli("track", "list")["tracks"]}[NAME]
for cl in cli("clip", "list", "--track-uuid", tr["trackUuid"])["clips"]:
    cb, ce = cl["clipBegin"], cl["clipEnd"]
    pts = []
    for k, d in bad:
        n = N[k]
        if not (cb <= n['s'] < ce): continue
        a, b = n['s'] - cb, min(n['e'], ce) - cb
        prev = N[k - 1] if k > 0 and N[k - 1]['e'] >= n['s'] - 10 else None
        if prev and abs(n['p'] - prev['p']) > 3: prev = None                # 跳得远的短音来不及滑：直接起在谱上的音
        glide = max(1, min(int((b - a) * 0.25), 40)) if prev else 0   # 滑音最多 40 tick（约 50 ms），最多占音符 1/4；前面是空拍就直接起在谱上的音
        if pts and pts[-1][0] >= a - 1: pts.pop()               # 和上一个补丁相连就不留空
        if prev: pts.append([a, round(prev['p'] + 0.5 * np.sign(n['p'] - prev['p']) * min(1, abs(n['p'] - prev['p'])), 3)])
        for t in range(a + glide, b, 24): pts.append([t, float(n['p'])])
        pts.append([b - 1, float(n['p'])]); pts.append([b, None])
    if not pts: continue
    while pts and pts[-1][1] is None: pts.pop()
    fn = f'{WORK}/pin_{NAME}_{cb}.json'; json.dump(pts, open(fn, 'w'))
    cli("vocalpitch", "write", "--clip-uuid", cl["clipUuid"], "--points", "@" + fn)
    print('片段', cb, '写入音高锚点', sum(1 for p in pts if p[1] is not None))
cli("project", "save")
