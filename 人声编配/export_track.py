"""把 ACE 工程里的一条轨单独导出成 wav（等合成完再导，失败自动重试）。
用法：.venv/bin/python -I 人声编配/export_track.py <轨名> <输出目录> [结束秒=290]
导出文件名是 <输出目录>/全曲_<轨名>.wav（ACE 会自动加 _<轨名> 后缀）。
"""
import json, subprocess, os, sys, time
C = "/Applications/ACE Studio.app/Contents/Helpers/acestudio-cli"; os.environ["ACESTUDIO_CLI_NO_AGENT_HINT"] = "1"
def cli(*a):
    r = subprocess.run([C, *a, "--json"], capture_output=True, text=True)
    try: return json.loads(r.stdout)
    except Exception: return {"_err": r.stderr[:300]}
name, out = sys.argv[1], os.path.abspath(sys.argv[2]); end = sys.argv[3] if len(sys.argv) > 3 else "290"
os.makedirs(out, exist_ok=True)
tu = {t["trackName"]: t["trackUuid"] for t in cli("track", "list")["tracks"]}[name]
for attempt in range(8):
    t0 = time.time(); idle = 0
    while idle < 3 and time.time() - t0 < 900:       # 刚改完 ACE 要过一会儿才开始合成：连续 3 次（约 15 秒）都没在合成才算完
        idle = 0 if cli("project", "synthesis-status").get("isSynthesizing") else idle + 1; time.sleep(5)
    j = cli("export", "audio", "--path", f"{out}/全曲.wav", "--scope", "tracks", "--track-uuid", tu,
            "--from", "0s", "--to", f"{end}s", "--format", "wav")
    if "jobId" not in j: print(j); time.sleep(10); continue
    jj = cli("job", "wait", j["jobId"])["jobs"][0]
    if jj["lifecycle"] == "succeeded": print("导出 ok", f"{out}/全曲_{name}.wav"); break
    print("失败", jj.get("errorCode"), "— 重试"); time.sleep(30)
else: sys.exit("导出失败")
