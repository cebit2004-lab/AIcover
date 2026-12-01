#!/usr/bin/env python3
"""Day 1《願愛無憂》MV：暖光房间背景图 + 歌词轮播（1080×1920，30 fps，配 1 分钟片段）。

画面：
  背景.jpg 缓慢推近（Ken Burns），暖光随响度轻微呼吸 → 歌词区一条柔和暗带 → 歌词轮播
  → 顶部标题 → 暗角 + 胶片颗粒；结尾互动提问，最后 1 秒淡到黑。
歌词轮播：同时显示当前行和上下各两行，换行时整体平滑上移；离当前行越远越小、越淡，
  当前行放大、最亮，已经唱到的字全亮、还没唱到的字稍暗。
弹唱元素（都在抖音底部文案区以上，不会被遮挡）：
  - 当前行上方标和弦名（弹唱谱样式），正在弹的和弦点亮成金色；时间读自 chords.json
  - 图里那把大吉他的六根弦随拨弦依次亮起、轻微振动，强拨弦时音孔飘出几颗暖光粒子

chords.json：每个和弦开始的时间。从这段音频识别：拍点 + 色度，按已知走向（C 调，主歌 C G Am Fmaj7，
  副歌 C G/B Am F，每个 2 拍）用动态规划定切换点（脚本没留在仓库，结果已核对过）。

lyrics.json：12 行歌词和每个字开始唱的时间（秒，相对片段开头）。从已发布的 Day 1 动画视频里
  按每个字点亮的时刻测出来（原来的 ACE 音符表不在这台机器上），误差约 1 帧。
抖音安全区：顶部 ~8% 有导航，底部 ~22% 有文案，右侧 ~12% 有点赞按钮；歌词放在中间偏上。

用法：
  venv/bin/python -I 抖音/願愛無憂/mv.py                          # 出完整视频
  venv/bin/python -I 抖音/願愛無憂/mv.py --preview DIR 1 5 40 59.5  # 只出这几秒的截图
输出：抖音/願愛無憂/願愛無憂_MV.mp4（音频直接用 願愛無憂_抖音.m4a，不重新编码）
"""
import json, math, subprocess, sys
from pathlib import Path
import numpy as np, librosa
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
BG = HERE / "背景.jpg"
AUDIO = HERE / "願愛無憂_抖音.m4a"
LYRICS = HERE / "lyrics.json"
CHORDS_JSON = HERE / "chords.json"
OUT = HERE / "願愛無憂_MV.mp4"
W, H, FPS = 1080, 1920, 30

SONG = "/System/Library/Fonts/Supplemental/Songti.ttc"
HEI = "/System/Library/Fonts/STHeiti Light.ttc"
F_TITLE = ImageFont.truetype(SONG, 92, index=2)       # Songti TC Bold（标题是繁体）
F_END = ImageFont.truetype(SONG, 54, index=6)
F_END2 = ImageFont.truetype(HEI, 38, index=1)
F_CHORD = ImageFont.truetype("/System/Library/Fonts/Supplemental/Georgia Italic.ttf", 34)
_fonts = {}
def lyr_font(size, bold):                              # 轮播里每行字号不一样，按整数字号缓存
    key = (int(round(size)), bold)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(SONG, key[0], index=1 if bold else 6)
    return _fonts[key]

# ---------- 轮播参数 ----------
CY = 800                     # 当前行的中心高度
SIZE_CUR, SIZE_FAR = 74, 46  # 当前行 / 其他行字号（副歌再大一点）
STEP, EXTRA = 112, 30        # 行距；当前行上下额外留的空
SCROLL = 0.6                 # 换行滚动用时（秒），在下一行开唱前 0.4 秒开始
LEAD = 0.4
END_CARD = 58.9              # 歌词收起、出互动提问
CHORD_RIGHT = W * 0.86       # 和弦名最右只到这里（右侧约 12% 是抖音的点赞、评论按钮）

# ---------- 音频：响度包络（暖光呼吸用）----------
y, sr = librosa.load(AUDIO.with_suffix(".wav"), sr=22050, mono=True)   # 同一音轨解码出的 wav
DUR = len(y) / sr
NF = int(DUR * FPS)
rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=sr // FPS)[0]
rms = np.clip(rms / np.percentile(rms, 95), 0, 1.2)
level = np.zeros_like(rms)                             # 快起慢落
for i in range(len(rms)):
    p = level[i - 1] if i else rms[0]
    level[i] = p + (rms[i] - p) * (0.4 if rms[i] > p else 0.05)
ons = librosa.onset.onset_strength(y=y, sr=sr, hop_length=sr // FPS)
ons = np.clip(ons / np.percentile(ons, 98), 0, 1.3)
pluck = np.zeros_like(ons)                             # 拨弦包络：起音顶上去，再指数衰减
for i in range(len(ons)):
    pluck[i] = max(ons[i], (pluck[i - 1] if i else 0) * 0.86)
def feat(a, k): return float(a[min(k, len(a) - 1)])

# ---------- 歌词 ----------
LINES = json.load(open(LYRICS))
for L in LINES:
    L["s"] = L["char_t"][0]
    L["show"] = L["s"] - LEAD                          # 开始滚到这一行的时刻

CHORDS = json.load(open(CHORDS_JSON))                  # [{t, chord}]，每个和弦开始弹的时间
for k, L in enumerate(LINES):                          # 每个和弦挂到它那一行：落在哪个字的时间里就标在哪个字上方
    lo = L["show"] if k else L["s"] - 0.7               # 第一行不挂前奏的和弦
    hi = LINES[k + 1]["show"] if k + 1 < len(LINES) else END_CARD
    L["chords"] = []
    for c in CHORDS:
        if not lo <= c["t"] < hi: continue
        ci = max([i for i, ct in enumerate(L["char_t"]) if ct <= c["t"] + 0.15], default=0)
        after = c["t"] > L["char_t"][-1] + 0.6              # 最后一个字唱完以后才换的和弦：放在行尾后面
        L["chords"].append(dict(t=c["t"], name=c["chord"], ci=ci, after=after))

def pos(t):
    """轮播位置：k 表示第 k 行在正中，小数表示正在滚动。开头停在 -1（第一行在下方等着）。"""
    p = -1.0
    for k, L in enumerate(LINES):
        u = (t - L["show"]) / SCROLL
        if u <= 0: break
        p = k - 1 + (u * u * (3 - 2 * u) if u < 1 else 1.0)
    return p

def offset_y(d):                                       # 与当前行相差 d 行时的中心高度
    return CY + math.copysign(STEP * abs(d) + EXTRA * min(1.0, abs(d)), d)

# ---------- 静态图层 ----------
src = Image.open(BG).convert("RGB")
ZOOM_MAX = 1.08
_sc = max(W / src.width, H / src.height) * ZOOM_MAX     # 先放大到最大推近时需要的尺寸，每帧只裁剪 + 缩小
BASE_W, BASE_H = math.ceil(src.width * _sc), math.ceil(src.height * _sc)
BASE = src.resize((BASE_W, BASE_H), Image.LANCZOS).filter(ImageFilter.UnsharpMask(2, 40, 2))
BASE_M = min(BASE_W / W, BASE_H / H)                    # = ZOOM_MAX：不推近时一个输出像素对应的底图像素

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
band = np.exp(-((yy - (CY + 20)) / 430) ** 2)           # 歌词区暗带（竖向高斯）
dim = 0.10 + 0.50 * band                               # 全画面压暗 10%，歌词区最多 60%
d2 = np.sqrt(((xx - W / 2) / (W * 0.78)) ** 2 + ((yy - H * 0.45) / (H * 0.65)) ** 2)
dim = 1 - (1 - dim) * (1 - np.clip((d2 - 0.6) / 0.6, 0, 1) ** 1.6 * 0.65)   # 再叠暗角
SHADE = Image.fromarray(np.dstack([np.full((H, W), 12, np.uint8), np.full((H, W), 8, np.uint8),
                                   np.full((H, W), 6, np.uint8), (dim * 255).astype(np.uint8)]), "RGBA")
dg = np.sqrt(((xx - 600) / 700) ** 2 + ((yy - 620) / 900) ** 2)       # 门口夕阳方向的暖光
WARM = np.exp(-dg ** 2)
WARM_RGBA = [Image.fromarray(np.dstack([np.full((H, W), 255, np.uint8), np.full((H, W), 170, np.uint8),
                                        np.full((H, W), 90, np.uint8), (WARM * a).astype(np.uint8)]), "RGBA")
             for a in np.linspace(0, 70, 8)]
nrng = np.random.default_rng(3)
GRAIN = []
for _ in range(6):
    n = nrng.normal(128, 60, (H // 2, W // 2)).clip(0, 255).astype(np.uint8)
    GRAIN.append(Image.fromarray(np.dstack([n, n, n, np.full_like(n, 12)]), "RGBA").resize((W, H), Image.NEAREST))
del yy, xx, band, dim, d2, dg

def background(t):
    z = 1 + (ZOOM_MAX - 1) * (t / DUR)                 # 匀速推近，同时略往门口（右上）移
    cw, ch = W * BASE_M / z, H * BASE_M / z
    u = t / DUR
    cx = BASE_W / 2 + (BASE_W - cw) / 2 * 0.25 * u
    cyy = BASE_H / 2 - (BASE_H - ch) / 2 * 0.2 * u
    box = (cx - cw / 2, cyy - ch / 2, cx + cw / 2, cyy + ch / 2)
    to_out = lambda px, py: ((px * _sc - box[0]) * W / cw, (py * _sc - box[1]) * H / ch)   # 原图坐标 → 画面坐标
    return BASE.resize((W, H), Image.BICUBIC, box=box).convert("RGBA"), to_out

# ---------- 图里那把大吉他：琴弦随拨弦发光 ----------
# 原图（768×1376）坐标：琴枕两端、琴桥下弦枕两端（低音 E 在左）
NUT = ((187.5, 616.5), (200.5, 614.5))
SADDLE = ((283.5, 897.0), (302.5, 891.5))
HOLE = (267.0, 835.0)                                   # 音孔中心
def lerp(a, b, u): return (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)
prng = np.random.default_rng(7)
MOTES = []                                              # 音孔飘出的暖光粒子：(出生时间, 水平漂移, 上升速度, 半径, 亮度)
_last = 0.0
for kk in range(1, len(pluck)):
    tt = kk / FPS
    if pluck[kk] > 0.55 and ons[kk] > ons[kk - 1] and tt - _last > 0.35:
        _last = tt
        for _ in range(1 + int(pluck[kk] > 0.9)):
            MOTES.append((tt, prng.uniform(-35, 35), prng.uniform(28, 60), prng.uniform(1.6, 3.4), prng.uniform(0.35, 0.7)))

def guitar_layer(t, k, to_out):
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0)); gd = ImageDraw.Draw(lay)
    for j in range(6):                                   # 六根弦依次亮起（像分解和弦），亮完慢慢暗下去
        pl = feat(pluck, max(0, k - j))
        a = 0.10 + 0.9 * min(1.0, pl)
        u = (j + 0.5) / 6
        p0, p1 = to_out(*lerp(NUT[0], NUT[1], u)), to_out(*lerp(SADDLE[0], SADDLE[1], u))
        nx, ny = p1[1] - p0[1], -(p1[0] - p0[0]); nl = math.hypot(nx, ny); nx, ny = nx / nl, ny / nl
        amp = 1.6 * min(1.0, pl) * math.sin(2 * math.pi * (9 + 2 * j) * t)
        pts = []
        for q in np.linspace(0, 1, 90):                  # 振动只在弦中段明显（两端固定）
            x, yq = p0[0] + (p1[0] - p0[0]) * q, p0[1] + (p1[1] - p0[1]) * q
            off = amp * math.sin(math.pi * q)
            pts.append((x + nx * off, yq + ny * off))
        gd.line(pts, fill=(255, 226, 170, int(135 * a)), width=2 if j < 3 else 1)
    hx, hy = to_out(*HOLE)
    for (t0, dx, v, r, br) in MOTES:                      # 暖光粒子：从音孔往上飘，2.6 秒内淡出
        age = t - t0
        if not 0 <= age < 2.6: continue
        x = hx + dx * age + 10 * math.sin(age * 2.2 + dx)
        yq = hy - v * age * (1 + 0.25 * age)
        al = br * min(1.0, age / 0.25) * (1 - age / 2.6) ** 1.3
        gd.ellipse([x - r, yq - r, x + r, yq + r], fill=(255, 214, 150, int(255 * al)))
    glow = lay.filter(ImageFilter.GaussianBlur(5))
    return glow, lay

def spaced_width(text, font, track):
    return sum(font.getlength(c) for c in text) + track * (len(text) - 1)

# ---------- 每一帧 ----------
def frame(k):
    t = k / FPS
    lv = float(level[min(k, len(level) - 1)])
    img, to_out = background(t)
    img.alpha_composite(WARM_RGBA[int(round(min(lv, 1.0) * 7))])
    img.alpha_composite(SHADE)
    g_glow, g_line = guitar_layer(t, k, to_out)
    img.alpha_composite(g_glow); img.alpha_composite(g_glow); img.alpha_composite(g_line)

    txt = Image.new("RGBA", (W, H), (0, 0, 0, 0)); td = ImageDraw.Draw(txt)
    ta = min(1.0, t / 1.2)
    title = "願愛無憂"
    tw = spaced_width(title, F_TITLE, 20); x = (W - tw) / 2
    for c in title:
        td.text((x, 200), c, font=F_TITLE, fill=(255, 238, 212, int(235 * ta))); x += F_TITLE.getlength(c) + 20

    # 歌词轮播
    la = min(1.0, max(0.0, (t - 0.6) / 0.8)) * min(1.0, max(0.0, (END_CARD + 0.5 - t) / 0.5))
    p = pos(t)
    if la > 0:
        for li, L in enumerate(LINES):
            d = li - p
            if abs(d) > 2.8: continue
            near = max(0.0, 1 - abs(d))                     # 1 = 正中
            a = la * min(1.0, max(0.0, (2.8 - abs(d)) / 0.8)) * (0.62 * (1 - near) + near) * (0.7 if abs(d) > 1.5 else 1)
            size = (SIZE_FAR + (SIZE_CUR - SIZE_FAR) * near) * (1.08 if L["chorus"] else 1.0)
            font = lyr_font(size, L["chorus"] or near > 0.5)
            track = size * (0.14 if L["chorus"] else 0.08)
            gap = size * 0.6 if L["chorus"] else 0
            text = L["text"]
            tw = spaced_width(text, font, track) + gap
            x = (W - tw) / 2
            yc = offset_y(d)
            asc, desc = font.getmetrics()
            ytop = yc - (asc + desc) / 2
            xs = []
            for ci, c in enumerate(text):
                xs.append(x)
                sung = min(1.0, max(0.0, (t - L["char_t"][ci]) / 0.12))
                lit = 1.0 - near * 0.32 * (1 - sung)        # 当前行：没唱到的字稍暗
                col = (int(255 * lit + 225 * (1 - lit)), int(238 * lit + 218 * (1 - lit)), int(208 * lit + 205 * (1 - lit)))
                td.text((x, ytop), c, font=font, fill=col + (int(255 * a * (0.62 + 0.38 * lit)),))
                x += font.getlength(c) + track + (gap if L["chorus"] and ci == 3 else 0)
            ca = a * min(1.0, max(0.0, (near - 0.35) / 0.5))   # 和弦名只跟着当前行出现
            if ca > 0:
                cxs, cx_min = [], -1e9                      # 从左往右排，不重叠
                for ch in L["chords"]:
                    cx = max(x + 6 if ch["after"] else xs[ch["ci"]] + 2, cx_min)
                    cxs.append(cx); cx_min = cx + F_CHORD.getlength(ch["name"]) + 14
                lim = CHORD_RIGHT                           # 再从右往左收：不进右侧点赞按钮那一栏
                for i in range(len(cxs) - 1, -1, -1):
                    cxs[i] = min(cxs[i], lim - F_CHORD.getlength(L["chords"][i]["name"]))
                    lim = cxs[i] - 10
                for ch, cx in zip(L["chords"], cxs):
                    on = min(1.0, max(0.0, (t - ch["t"]) / 0.15))
                    nxt = [c2["t"] for c2 in CHORDS if c2["t"] > ch["t"]]
                    sounding = on * (1.0 if not nxt or t < nxt[0] else 0.0)   # 正在弹的和弦最亮
                    al = ca * (0.42 + 0.3 * on + 0.28 * sounding)
                    col = (int(232 + 23 * sounding), int(196 + 20 * sounding), int(128 + 30 * sounding))
                    td.text((cx, ytop - 44), ch["name"], font=F_CHORD, fill=col + (int(255 * al),))

    if t >= END_CARD:
        ea = min(1.0, (t - END_CARD) / 0.7)
        l1, l2 = "你还想听哪首歌的不插电版？", "评论区告诉我"
        td.text(((W - F_END.getlength(l1)) / 2, CY - 50), l1, font=F_END, fill=(255, 236, 205, int(240 * ea)))
        td.text(((W - F_END2.getlength(l2)) / 2, CY + 40), l2, font=F_END2, fill=(235, 215, 190, int(200 * ea)))

    a_ = txt.getchannel("A")                                # 文字阴影（深色、模糊）+ 当前行一点暖色辉光
    shadow = Image.merge("RGBA", (Image.new("L", (W, H), 10), Image.new("L", (W, H), 6), Image.new("L", (W, H), 4),
                                  a_.point(lambda v: int(v * 0.85)))).filter(ImageFilter.GaussianBlur(7))
    img.alpha_composite(shadow, (0, 3))
    img.alpha_composite(Image.merge("RGBA", (*txt.split()[:3], a_.point(lambda v: int(v * 0.35))))
                        .filter(ImageFilter.GaussianBlur(12)))
    img.alpha_composite(txt)
    img.alpha_composite(GRAIN[k % len(GRAIN)])
    if t > DUR - 1.0:
        img = Image.blend(img, Image.new("RGBA", (W, H), (0, 0, 0, 255)), min(1.0, (t - (DUR - 1.0)) / 1.0))
    return img.convert("RGB")

if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--preview":
        out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
        for s in sys.argv[3:]:
            frame(int(float(s) * FPS)).save(out / f"preview_{float(s):05.1f}s.png")
        print("预览写到", out); sys.exit()
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-i", str(AUDIO), "-map", "0:v", "-map", "1:a",
                           "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                           "-c:a", "copy", "-shortest", "-movflags", "+faststart", str(OUT)], stdin=subprocess.PIPE)
    for k in range(NF):
        ff.stdin.write(frame(k).tobytes())
        if k % 150 == 0: print(f"{k}/{NF}", flush=True)
    ff.stdin.close(); ff.wait()
    print(f"{OUT.name}：{NF / FPS:.1f} 秒，{W}x{H}，{FPS} fps")
