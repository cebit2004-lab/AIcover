#!/usr/bin/env python3
"""Day 1《願愛無憂》抖音动画：雨夜窗边（1080×1920，30 fps，配 1 分钟片段）。

画面（由远到近）：
  深夜蓝底 → 窗外虚焦的城市灯光（缓慢漂移、闪烁，随音乐亮一点）→ 左下台灯暖光（随响度呼吸）
  → 远处雨丝 → 玻璃上的水珠（少数会往下滑，留下水痕）→ 底部六根吉他弦（随拨弦振动）
  → 标题 + 一句文案 + 逐字点亮的歌词 → 暗角 + 胶片颗粒
结尾 2.5 秒：互动提问。画面里不写"AI 演唱"，发布时要勾选「AI 生成内容」并在文案里注明。

歌词和每个字的时间读自 人声编配/願愛無憂/score_ab_notes.json（ACE 工程的音符表，120 BPM 固定，960 tick/秒；不进 git）。
抖音安全区：顶部 ~8% 有导航，底部 ~22% 有文案，右侧 ~12% 有点赞按钮，歌词都放在中间。

用法：
  .venv/bin/python -I 抖音/Day01_願愛無憂/animate.py                 # 出完整视频
  .venv/bin/python -I 抖音/Day01_願愛無憂/animate.py --preview DIR 1 5 40 59.5   # 只出这几秒的截图
输出：ACE导出/Day01_願愛無憂/Day01_願愛無憂_动画.mp4
"""
import json, math, random, subprocess, sys
from pathlib import Path
import numpy as np, librosa
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[2]
AUDIO = ROOT / "ACE导出" / "Day01_願愛無憂" / "Day01_願愛無憂_1分钟.wav"
NOTES = ROOT / "人声编配" / "願愛無憂" / "score_ab_notes.json"
OUT = ROOT / "ACE导出" / "Day01_願愛無憂" / "Day01_願愛無憂_动画.mp4"
START = 27.6                       # 片段在全曲里的起点（和 clip.py 一致）
W, H, FPS = 1080, 1920, 30
rng = random.Random(11)

SONG = "/System/Library/Fonts/Supplemental/Songti.ttc"
HEI = "/System/Library/Fonts/STHeiti Light.ttc"
F_TITLE = ImageFont.truetype(SONG, 104, index=2)      # Songti TC Bold（标题是繁体）
F_SUB = ImageFont.truetype(SONG, 38, index=3)         # Songti SC Light（标题下的一句文案）
F_LYR = ImageFont.truetype(SONG, 66, index=6)         # Songti SC Regular
F_CHO = ImageFont.truetype(SONG, 80, index=1)         # Songti SC Bold（副歌）
F_NEXT = ImageFont.truetype(SONG, 46, index=6)
F_END = ImageFont.truetype(SONG, 54, index=6)
F_END2 = ImageFont.truetype(HEI, 38, index=1)

# ---------- 音频特征 ----------
y, sr = librosa.load(AUDIO, sr=22050, mono=True)
DUR = len(y) / sr
NF = int(DUR * FPS)
hop = sr // FPS
rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0]
rms = np.clip(rms / np.percentile(rms, 95), 0, 1.2)
level = np.zeros_like(rms)                                   # 快起慢落
for i in range(len(rms)):
    p = level[i - 1] if i else rms[0]
    level[i] = p + (rms[i] - p) * (0.5 if rms[i] > p else 0.06)
ons = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
ons = np.clip(ons / np.percentile(ons, 98), 0, 1.3)
pluck = np.zeros_like(ons)                                   # 拨弦包络：起音就顶上去，再指数衰减
for i in range(len(ons)):
    pluck[i] = max(ons[i], (pluck[i - 1] if i else 0) * 0.88)
def feat(a, k): return float(a[min(k, len(a) - 1)])

# ---------- 歌词：每个字的起止时间 ----------
LINES = [8, 8, 6, 6, 10, 9, 9, 6, 7, 8, 8, 8]          # 每行字数（按乐句断行）
CHORUS = {10, 11}                                        # 副歌两行：大字，四字一组
notes = [n for n in json.load(open(NOTES)) if START * 960 <= n["pos"] < (START + DUR) * 960]
chars = []
for n in notes:
    t0, t1 = n["pos"] / 960 - START, (n["pos"] + n["dur"]) / 960 - START
    if "一" <= n["lyric"][:1] <= "鿿":
        chars.append([n["lyric"], t0, t1])
    elif chars:
        chars[-1][2] = t1                                   # 连音 "-"：延长上一个字
assert len(chars) == sum(LINES), f"歌词 {len(chars)} 个字，断行合计 {sum(LINES)}"
lines, i = [], 0
for k, cnt in enumerate(LINES):
    lines.append(dict(chars=chars[i:i + cnt], chorus=k in CHORUS)); i += cnt
for k, L in enumerate(lines):
    L["s"] = L["chars"][0][1]
    L["e"] = L["chars"][-1][2]
for k, L in enumerate(lines):                               # 显示时段：提前 0.5 秒出现，下一行出现时淡出
    L["show"] = L["s"] - 0.5
    L["hide"] = lines[k + 1]["s"] - 0.5 if k + 1 < len(lines) else L["e"] + 0.6
END_CARD = lines[-1]["hide"] + 0.1

# ---------- 静态图层 ----------
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
top, bot = np.array([10, 16, 30], np.float32), np.array([30, 24, 30], np.float32)
g = (yy / H)[..., None]
BASE = top * (1 - g) + bot * g
d = np.sqrt(((xx - 120) / 1.0) ** 2 + ((yy - 1600) / 1.15) ** 2)          # 台灯暖光
GLOW = (np.exp(-(d / 760) ** 2)[..., None] * np.array([255, 150, 60], np.float32))
d2 = np.sqrt(((xx - W / 2) / (W * 0.75)) ** 2 + ((yy - H * 0.46) / (H * 0.62)) ** 2)
VIGNETTE = Image.fromarray(np.dstack([np.zeros((H, W, 3), np.uint8),
                                      (np.clip((d2 - 0.55) / 0.6, 0, 1) ** 1.6 * 200).astype(np.uint8)]), "RGBA")
nrng = np.random.default_rng(3)
GRAIN = []
for _ in range(6):
    n = nrng.normal(128, 60, (H // 2, W // 2)).clip(0, 255).astype(np.uint8)
    a = np.full_like(n, 16)
    GRAIN.append(Image.fromarray(np.dstack([n, n, n, a]), "RGBA").resize((W, H), Image.NEAREST))
del yy, xx, d, d2, g

def soft_disc(r, color, blur, rim=0.45):
    s = int(r * 2 + blur * 4 + 4)
    c = s / 2
    yy, xx = np.mgrid[0:s, 0:s]
    rn = np.sqrt((xx - c) ** 2 + (yy - c) ** 2) / r
    a = np.where(rn <= 1, 0.55 + rim * rn ** 5, 0.0)
    im = Image.fromarray(np.dstack([np.full((s, s), v, np.uint8) for v in color] + [(a * 255).astype(np.uint8)]), "RGBA")
    return im.filter(ImageFilter.GaussianBlur(blur))

def with_alpha(im, k):
    r, g_, b, a = im.split()
    return Image.merge("RGBA", (r, g_, b, a.point(lambda v: int(v * k))))

# 窗外虚焦灯光
PAL = [(255, 176, 92), (255, 205, 130), (255, 150, 80), (110, 170, 215), (235, 105, 80), (255, 225, 170)]
BOKEH = []
for _ in range(46):
    r = rng.uniform(22, 105)
    col = rng.choices(PAL, weights=[5, 4, 3, 2, 1, 2])[0]
    spr = soft_disc(r, col, blur=2 + r / 16)
    lv = [with_alpha(spr, k / 8) for k in range(1, 9)]
    BOKEH.append(dict(x=rng.uniform(-60, W + 60), y=rng.uniform(80, 1450) if rng.random() < .85 else rng.uniform(1450, 1800),
                      vx=rng.uniform(-9, 9), base=rng.uniform(0.25, 0.75) * (0.8 if r > 70 else 1.0),
                      f=rng.uniform(0.08, 0.35), ph=rng.uniform(0, 6.3), lv=lv, half=spr.size[0] / 2))

# 玻璃上的水珠
def drop_sprite(r):
    s = int(r * 2 + 6); c = s / 2
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0)); dr = ImageDraw.Draw(im)
    dr.ellipse([c - r, c - r, c + r, c + r], fill=(190, 205, 225, 38), outline=(10, 14, 22, 90), width=max(1, int(r / 4)))
    hr = max(1.0, r * 0.28)
    dr.ellipse([c - r * 0.45 - hr, c - r * 0.45 - hr, c - r * 0.45 + hr, c - r * 0.45 + hr], fill=(255, 250, 240, 190))
    return im.filter(ImageFilter.GaussianBlur(0.6))
DROPS = [dict(x=rng.uniform(0, W), y=rng.uniform(0, H), spr=drop_sprite(rng.uniform(2.5, 8.5))) for _ in range(120)]
SLIDERS = [dict(x=rng.uniform(40, W - 40), y0=rng.uniform(-100, 900), r=rng.uniform(6, 10.5), v=rng.uniform(110, 260),
                rest=rng.uniform(3, 9), off=rng.uniform(0, 20), wob=rng.uniform(0.5, 1.6)) for _ in range(8)]
for s in SLIDERS:
    s["spr"] = drop_sprite(s["r"])
    s["period"] = s["rest"] + (H + 200 - s["y0"]) / s["v"]

# 远处雨丝
RAIN = [dict(x=rng.uniform(-200, W), y=rng.uniform(0, H), v=rng.uniform(1300, 2300), l=rng.uniform(40, 95),
             a=rng.randint(18, 48)) for _ in range(110)]

# 吉他弦
STR_Y0, STR_GAP, STR_X0, STR_X1 = 1268, 19, 70, 1010
STR_W = [4, 3, 3, 2, 2, 1]
STR_F = [1.3, 1.7, 2.2, 2.9, 3.6, 4.4]

def spaced_width(text, font, track):
    return sum(font.getlength(c) for c in text) + track * (len(text) - 1)

# ---------- 每一帧 ----------
def frame(k):
    t = k / FPS
    lv, pl = feat(level, k), feat(pluck, k)
    arr = BASE + GLOW * (0.22 + 0.30 * min(lv, 1.0))
    img = Image.fromarray(arr.clip(0, 255).astype(np.uint8), "RGB").convert("RGBA")

    for b in BOKEH:
        a = b["base"] * (0.78 + 0.22 * math.sin(2 * math.pi * b["f"] * t + b["ph"])) * (0.85 + 0.3 * min(lv, 1))
        idx = max(0, min(7, int(round(a * 8)) - 1))
        x = (b["x"] + b["vx"] * t + 120) % (W + 240) - 120
        img.alpha_composite(b["lv"][idx], (int(x - b["half"]), int(b["y"] - b["half"])))

    rain = Image.new("RGBA", (W, H), (0, 0, 0, 0)); dr = ImageDraw.Draw(rain)
    for r in RAIN:
        yy = (r["y"] + r["v"] * t) % (H + 200) - 100
        x = r["x"] + 0.14 * yy
        dr.line([(x, yy), (x + 0.14 * r["l"], yy + r["l"])], fill=(175, 195, 225, r["a"]), width=2)
    for s in SLIDERS:                                       # 下滑的水珠和水痕
        ph = (t + s["off"]) % s["period"]
        ys = s["y0"] + max(0.0, ph - s["rest"]) * s["v"]
        xs = s["x"] + s["wob"] * 6 * math.sin(ys / 70)
        if ys > s["y0"] + 4:
            pts = [(s["x"] + s["wob"] * 6 * math.sin(q / 70), q) for q in np.linspace(max(s["y0"], ys - 360), ys, 24)]
            dr.line(pts, fill=(200, 215, 235, 20), width=max(2, int(s["r"] * 0.5)))
        s["now"] = (xs, ys)
    img.alpha_composite(rain)
    for dp in DROPS:
        img.alpha_composite(dp["spr"], (int(dp["x"]), int(dp["y"])))
    for s in SLIDERS:
        xs, ys = s["now"]
        if -20 < ys < H + 20:
            img.alpha_composite(s["spr"], (int(xs - s["spr"].size[0] / 2), int(ys - s["spr"].size[1] / 2)))

    # 吉他弦
    band = Image.new("RGBA", (W, 200), (0, 0, 0, 0)); bd = ImageDraw.Draw(band)
    for j in range(6):
        y0 = 40 + j * STR_GAP
        amp = (1.5 + 13 * pl) * (1.15 - j * 0.07)
        osc = math.sin(2 * math.pi * STR_F[j] * 7 * t + j)
        pts = []
        for q in np.linspace(0, 1, 70):
            yq = y0 + amp * osc * (math.sin(math.pi * q) + 0.25 * math.sin(3 * math.pi * q) * math.sin(13 * t + j))
            pts.append((STR_X0 + q * (STR_X1 - STR_X0), yq))
        bd.line(pts, fill=(232, 200, 150, 150 + int(70 * min(pl, 1))), width=STR_W[j])
    glow = band.filter(ImageFilter.GaussianBlur(6))
    img.alpha_composite(glow, (0, STR_Y0 - 40)); img.alpha_composite(band, (0, STR_Y0 - 40))

    # 文字
    txt = Image.new("RGBA", (W, H), (0, 0, 0, 0)); td = ImageDraw.Draw(txt)
    ta = min(1.0, t / 1.2)
    title = "願愛無憂"
    tw = spaced_width(title, F_TITLE, 22); x = (W - tw) / 2
    for c in title:
        td.text((x, 210), c, font=F_TITLE, fill=(255, 238, 212, int(235 * ta))); x += F_TITLE.getlength(c) + 22
    sub = "下雨的夜里，愿你爱得无忧"
    sw = spaced_width(sub, F_SUB, 4); x = (W - sw) / 2
    for c in sub:
        td.text((x, 356), c, font=F_SUB, fill=(238, 222, 200, int(185 * ta))); x += F_SUB.getlength(c) + 4

    for li, L in enumerate(lines):
        if not (L["show"] <= t < L["hide"] + 0.35): continue
        fa = min(1.0, (t - L["show"]) / 0.35) * min(1.0, max(0.0, (L["hide"] + 0.35 - t) / 0.35))
        font = F_CHO if L["chorus"] else F_LYR
        track = 10 if L["chorus"] else 6
        cs = L["chars"]
        gap = 46 if L["chorus"] else 0
        tw = spaced_width("".join(c[0] for c in cs), font, track) + gap
        x = (W - tw) / 2; ybase = 960 if L["chorus"] else 975
        rise = 14 * (1 - min(1.0, (t - L["show"]) / 0.5))
        for ci, (c, c0, c1) in enumerate(cs):
            on = min(1.0, max(0.0, (t - c0) / 0.14))
            col = tuple(int(dv + (bv - dv) * on) for dv, bv in zip((190, 192, 205), (255, 236, 205)))
            td.text((x, ybase + rise), c, font=font, fill=col + (int(255 * fa * (0.42 + 0.58 * on)),))
            x += font.getlength(c) + track + (gap if L["chorus"] and ci == 3 else 0)
        if li + 1 < len(lines) and t < L["hide"]:            # 下一行预告（小、暗）
            nx = "".join(c[0] for c in lines[li + 1]["chars"])
            if lines[li + 1]["chorus"]: nx = nx[:4] + "  " + nx[4:]
            td.text(((W - F_NEXT.getlength(nx)) / 2, 1092), nx, font=F_NEXT, fill=(200, 200, 212, int(80 * fa)))

    if t >= END_CARD:
        ea = min(1.0, (t - END_CARD) / 0.8)
        l1, l2 = "你还想听哪首歌的不插电版？", "评论区告诉我"
        td.text(((W - F_END.getlength(l1)) / 2, 960), l1, font=F_END, fill=(255, 236, 205, int(240 * ea)))
        td.text(((W - F_END2.getlength(l2)) / 2, 1050), l2, font=F_END2, fill=(235, 215, 190, int(190 * ea)))

    tg = txt.filter(ImageFilter.GaussianBlur(9))
    img.alpha_composite(tg); img.alpha_composite(txt)
    img.alpha_composite(VIGNETTE)
    img.alpha_composite(GRAIN[k % len(GRAIN)])
    if t > DUR - 1.0:                                       # 最后 1 秒淡到黑
        img = Image.blend(img, Image.new("RGBA", (W, H), (0, 0, 0, 255)), min(1.0, (t - (DUR - 1.0)) / 1.0))
    return img.convert("RGB")

if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--preview":
        out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
        for s in sys.argv[3:]:
            frame(int(float(s) * FPS)).save(out / f"preview_{float(s):05.1f}s.png")
        print("预览写到", out); sys.exit()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-i", str(AUDIO), "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart",
                           str(OUT)], stdin=subprocess.PIPE)
    for k in range(NF):
        ff.stdin.write(frame(k).tobytes())
        if k % 150 == 0: print(f"{k}/{NF}", flush=True)
    ff.stdin.close(); ff.wait()
    print(f"{OUT.name}：{NF / FPS:.1f} 秒，{W}x{H}，{FPS} fps")
