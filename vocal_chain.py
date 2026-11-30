#!/usr/bin/env python3
"""RoFormer 三步人声分离：分离人声 → 去和声 → 去混响。

用法：
    .venv/bin/python vocal_chain.py 歌曲.mp3 [更多歌曲...] [--out 人声分离] [--steps 3]

每首歌输出到 <out>/<歌名>/：
    1_人声.wav / 1_伴奏.wav            Mel-Band RoFormer（Kim）
    2_主唱.wav / 2_和声.wav            Mel-Roformer Karaoke（aufr33 & viperx）
    3_主唱_干声.wav / 3_混响.wav       Mel-Band RoFormer De-Reverb（anvuew）
"""
import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / ".models"

# (模型文件, 输入文件, {模型输出的音轨名(小写): 保存的文件名})
STEPS = [
    ("vocals_mel_band_roformer.ckpt", None,
     {"vocals": "1_人声.wav", "other": "1_伴奏.wav", "instrumental": "1_伴奏.wav"}),
    ("mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt", "1_人声.wav",
     {"vocals": "2_主唱.wav", "instrumental": "2_和声.wav", "other": "2_和声.wav"}),
    ("dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt", "2_主唱.wav",
     {"noreverb": "3_主唱_干声.wav", "reverb": "3_混响.wav"}),
]


def run_step(separator_cls, model, src: Path, names: dict, dest: Path) -> float:
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        sep = separator_cls(output_dir=tmp, model_file_dir=str(MODEL_DIR),
                            output_format="WAV", log_level=30)
        sep.load_model(model_filename=model)
        outputs = sep.separate(str(src))
        for f in outputs:
            p = Path(f) if Path(f).is_absolute() else Path(tmp) / f
            m = re.search(r"_\(([^)]+)\)", p.name)
            stem = m.group(1).lower() if m else ""
            target = names.get(stem)
            if not target:
                raise RuntimeError(f"无法识别的输出音轨：{p.name}")
            shutil.move(str(p), dest / target)
    return time.time() - t0


def process(song: Path, out_root: Path, n_steps: int) -> None:
    from audio_separator.separator import Separator

    dest = out_root / song.stem
    dest.mkdir(parents=True, exist_ok=True)
    print(f"\n== {song.name} → {dest}")
    # 有的机器上 audio-separator 读不了 m4a / webm，先用 ffmpeg 转成 WAV
    tmp_wav = None
    if song.suffix.lower() not in (".wav", ".flac"):
        tmp_wav = dest / "_input.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(song), str(tmp_wav)], check=True)
    try:
        for i, (model, src_name, names) in enumerate(STEPS[:n_steps], 1):
            src = (tmp_wav or song) if src_name is None else dest / src_name
            secs = run_step(Separator, model, src, names, dest)
            outs = " / ".join(sorted(set(names.values())))
            print(f"  步骤 {i}：{outs}（{secs:.0f} 秒）")
    finally:
        if tmp_wav and tmp_wav.exists():
            tmp_wav.unlink()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "人声分离")
    ap.add_argument("--steps", type=int, choices=[1, 2, 3], default=3,
                    help="只跑前几步（默认 3）")
    args = ap.parse_args()

    missing = [s for s in args.songs if not s.is_file()]
    if missing:
        print("找不到文件：", *missing, sep="\n  ")
        return 1
    for song in args.songs:
        process(song.resolve(), args.out, args.steps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
