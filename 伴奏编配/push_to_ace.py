#!/usr/bin/env python3
"""把 parts.json 写进正在运行的 ACE Studio 工程。

已有同名轨道会复用，片段里的音符整体替换，所以改了和弦表后可以反复运行：
    .venv/bin/python 伴奏编配/arrange.py
    .venv/bin/python 伴奏编配/push_to_ace.py
"""
import json, os, re, subprocess, sys
from pathlib import Path

CLI = "/Applications/ACE Studio.app/Contents/Helpers/acestudio-cli"
ENV = dict(os.environ, ACESTUDIO_CLI_NO_AGENT_HINT="1")
BAR = 1920
CLIP_BARS = 116

# 轨道名 → (parts.json 里的声部, 音源, 片段类型)
TRACKS = {
    "伴奏_钢琴":    ("piano",   None,             "genericMidi"),  # 无音源 = ACE 自带钢琴采样
    "伴奏_大提琴":  ("cello",   "instrument:45",  "instrument"),   # Cello - HR Sounds 3
    "伴奏_小提琴组": ("violins", "instrument:21",  "instrument"),   # Violins 1 (12)
}


def cli(*args):
    r = subprocess.run([CLI, *args, "--json"], capture_output=True, text=True, env=ENV)
    if r.returncode:
        raise SystemExit(f"acestudio-cli {' '.join(args[:2])} 失败：{r.stderr.strip()[:400]}")
    return json.loads(r.stdout) if r.stdout.strip() else {}


def tracks():
    return cli("track", "list")["tracks"]


def main():
    parts_file = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "JMQ" / "parts.json"
    parts = json.load(open(parts_file))

    existing = {t["trackName"]: t for t in tracks()}

    for name, (part, source, ctype) in TRACKS.items():
        notes = parts[part]
        if name in existing:                       # 已有：复用轨道和片段，整体替换音符
            idx = existing[name]["trackIndex"]
            cu = cli("clip", "list", "--track-index", str(idx))["clips"][0]["clipUuid"]
            cli("clip", "replace-content", "--clip-uuid", cu, "--notes", json.dumps(notes))
        else:
            if source:
                t = cli("track", "create", "--source", source)
            else:
                t = cli("track", "create", "--type", "genericMidi")
            idx, uuid = t["trackIndex"], t["trackUuid"]
            cli("track", "rename", "--track-uuid", uuid, "--new-name", name)
            clip = cli("clip", "create", "--type", ctype, "--track-index", str(idx),
                       "--pos", "0t", "--dur", f"{CLIP_BARS * BAR}t", "--name", name)
            cu = clip.get("clipUuid") or clip["clip"]["clipUuid"]
            for i in range(0, len(notes), 400):
                cli("note", "add", "--clip-uuid", cu, "--notes", json.dumps(notes[i:i + 400]))
        if part == "piano":
            set_piano_velocity(cu, parts_file.parent / "chords.txt")
        print(f"{name}: 轨道 {idx}，{len(notes)} 个音")


# 钢琴力度：(安静段落, 副歌) × (左手低音, 右手)
VELOCITY = {("soft", "lh"): 58, ("soft", "rh"): 48, ("loud", "lh"): 66, ("loud", "rh"): 56,
            ("end", "lh"): 50, ("end", "rh"): 50}


def set_piano_velocity(clip_uuid, chords_txt):
    section = {}
    for line in Path(chords_txt).read_text().splitlines():
        line = re.split(r'(?:^|\s)#', line)[0].split()
        if line:
            section[int(line[0])] = line[1]
    groups = {}
    notes = cli("midiparam", "velocity", "--clip-uuid", clip_uuid)["notes"]
    pitches = {n["noteUuid"]: n["pitch"] for n in _note_content(clip_uuid)}
    for n in notes:
        sec = section.get(n["pos"] // BAR + 1, "verse")
        level = "loud" if sec in ("chorus", "instchorus") else "end" if sec == "end" else "soft"
        hand = "lh" if pitches[n["noteUuid"]] < 50 else "rh"
        groups.setdefault(VELOCITY[(level, hand)], []).append(n["noteUuid"])
    for vel, uuids in groups.items():
        for i in range(0, len(uuids), 200):
            cli("midiparam", "set-velocity", *sum((["--note-uuid", u] for u in uuids[i:i + 200]), []),
                "--velocity", str(vel))


def _note_content(clip_uuid):
    for t in tracks():
        if t["trackName"] == "伴奏_钢琴":
            return cli("clip", "note-content", "--track-index", str(t["trackIndex"]), "--clip-index", "0")["notes"]
    raise SystemExit("找不到 伴奏_钢琴 轨道")


if __name__ == "__main__":
    main()
