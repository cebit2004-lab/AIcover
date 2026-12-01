"""给每句开头加 ACE 自己的吸气声（真人每句前都会换气；没有换气是很明显的 AI 痕迹）。
只加在前面有空的句首音上，长度在 ACE 允许的范围里随机一点，每句不一样。
用法：.venv/bin/python -I 人声编配/breaths.py <轨名> [种子=3]
"""
import json, subprocess, os, sys, numpy as np
C = "/Applications/ACE Studio.app/Contents/Helpers/acestudio-cli"; os.environ["ACESTUDIO_CLI_NO_AGENT_HINT"] = "1"
def cli(*a):
    r = subprocess.run([C, *a, "--json"], capture_output=True, text=True)
    if r.returncode: raise SystemExit(f"{a[:3]} 失败: {r.stderr[:400]}")
    return json.loads(r.stdout) if r.stdout.strip() else {}
NAME = sys.argv[1]; rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
tr = {t["trackName"]: t for t in cli("track", "list")["tracks"]}[NAME]
for cl in cli("clip", "list", "--track-uuid", tr["trackUuid"])["clips"]:
    n = 0
    for x in cli("breath", "list", "--clip-uuid", cl["clipUuid"])["notes"]:
        lo, hi = x["minLenSec"], x["maxLenSec"]
        if lo <= 0 or hi - lo < 0.05: continue                     # 前面没地方换气
        want = min(hi, lo + rng.uniform(0.05, 0.22))               # 能听到的吸气约 0.2–0.4 秒
        cli("breath", "set", "--note-uuid", x["noteUuid"], "--len", f"{want:.3f}s"); n += 1
    print("片段", cl["clipBegin"], "加换气", n, "处")
cli("project", "save")
