#!/usr/bin/env python3
"""Day 1《願愛無憂》MV · 吉他界面（铺满版）：1080×1920，30 fps，配 1 分钟片段。

版面（和 layout_mock.py 的 full 版式一致）：
  上 60%：标题 + 歌词轮播（当前行放大，上方标和弦，正在弹的和弦点亮）
  下面：吉他指板横向铺满（琴枕在左，第 0–11 品），背后垫一块模糊压暗的底、上下羽化回原图；
        乐器下方（抖音文案区）是正常底图。右侧点赞/收藏按钮下面只有第 10 品以后的品丝和琴弦，按弦点都在左边。
动起来的部分：
  - 指板上的金色圆点 = 当前和弦的按弦手指，换和弦时旧的淡出、新的淡入
  - 拨弦：每个音按吉他分谱的时间，对应那根弦从按弦处往右亮起、振动、衰减；被拨的手指点轻轻一闪
  - 指板左上角：当前和弦大字 + 这一段的和弦走向
  - 背景缓慢推近；结尾互动提问，最后 1 秒淡到黑

数据（都在本目录）：
  lyrics.json        歌词和每个字开始唱的时间
  chords.json        每个和弦开始的时间
  guitar_notes.json  吉他分谱在这 61 秒里的每个音（时间相对片段开头，音高已移到 C 调）。
                     来自 伴奏编配/願愛無憂/願愛無憂_吉他.mid（git 里有）：按它自带的节拍表换算成秒，
                     和片段音频对齐在全曲 27.6 秒（就是 clip.py 的起点），整体升 5 个半音（G 调 → C 调）。

用法：
  venv/bin/python -I 抖音/願愛無憂/mv_guitar.py                          # 出完整视频
  venv/bin/python -I 抖音/願愛無憂/mv_guitar.py --preview DIR 3 23 41.5   # 只出这几秒的截图
输出：抖音/願愛無憂/願愛無憂_MV_吉他铺满.mp4（音频直接用 願愛無憂_抖音.m4a，不重新编码）
"""
import json, math, subprocess, sys
from pathlib import Path
import numpy as np, librosa
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
BG = HERE / "背景.jpg"
AUDIO = HERE / "願愛無憂_抖音.m4a"
OUT = HERE / "願愛無憂_MV_吉他铺满.mp4"
W, H, FPS = 1080, 1920, 30

SONG = "/System/Library/Fonts/Supplemental/Songti.ttc"
HEI = "/System/Library/Fonts/STHeiti Light.ttc"
GEORGIA_I = "/System/Library/Fonts/Supplemental/Georgia Italic.ttf"
F_TITLE = ImageFont.truetype(SONG, 92, index=2)
F_END = ImageFont.truetype(SONG, 54, index=6)
F_END2 = ImageFont.truetype(HEI, 38, index=1)
F_CHORD = ImageFont.truetype(GEORGIA_I, 34)
F_CHORD_BIG = ImageFont.truetype(GEORGIA_I, 64)
F_SMALL = ImageFont.truetype(HEI, 26, index=1)
_fonts = {}
def lyr_font(size, bold):
    key = (int(round(size)), bold)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(SONG, key[0], index=1 if bold else 6)
    return _fonts[key]

# ---------- 版面参数 ----------
SPLIT = int(H * 0.60)                       # 1152：上面歌词区 / 下面乐器区
CY = 700                                    # 当前歌词行中心
SIZE_CUR, SIZE_FAR = 72, 46
STEP, EXTRA = 112, 30
SCROLL, LEAD = 0.6, 0.4                     # 换行滚动用时；下一行开唱前多久开始滚
END_CARD = 58.9
CHORD_RIGHT = W * 0.86                      # 歌词上方的和弦名最右只到这里（右侧是点赞按钮）
PAD_BOX = (-200, 1185, W + 200, 1480)       # 乐器背后的底（羽化前）
PAD_FEATHER, PANEL_A = 55, 170
GX0, GX1, GYC, GNH, NFRETS = 80, W + 10, 1345, 200, 11   # 指板：琴枕 x、右端 x、中心 y、宽度、画到第几品
ZOOM_MAX = 1.05

# ---------- 数据 ----------
LINES = json.load(open(HERE / "lyrics.json"))
CHORDS = json.load(open(HERE / "chords.json"))
NOTES = json.load(open(HERE / "guitar_notes.json"))
for L in LINES:
    L["s"] = L["char_t"][0]; L["show"] = L["s"] - LEAD
CHORUS_T = LINES[10]["s"] - LEAD                       # 第 11 行起是副歌
for k, L in enumerate(LINES):                          # 歌词上方的和弦：挂到换和弦时正在唱的字上
    lo = L["show"] if k else L["s"] - 0.7
    hi = LINES[k + 1]["show"] if k + 1 < len(LINES) else END_CARD
    L["chords"] = []
    for c in CHORDS:
        if not lo <= c["t"] < hi: continue
        ci = max([i for i, ct in enumerate(L["char_t"]) if ct <= c["t"] + 0.15], default=0)
        L["chords"].append(dict(t=c["t"], name=c["chord"], ci=ci, after=c["t"] > L["char_t"][-1] + 0.6))

def chord_at(t):
    cur = None
    for c in CHORDS:
        if c["t"] <= t: cur = c
    return cur

# ---------- 吉他：指法和每个音落在哪根弦 ----------
OPEN = [40, 45, 50, 55, 59, 64]                         # 低音 E → 高音 e
SHAPES = {"C": [None, 3, 2, 0, 1, 0], "G": [3, 2, 0, 0, 0, 3], "Am": [None, 0, 2, 2, 1, 0],
          "Fmaj7": [None, None, 3, 2, 1, 0], "F": [None, None, 3, 2, 1, 1], "G/B": [None, 2, 0, 0, 0, 3]}
for n in NOTES:
    c = chord_at(n["t"] + 0.08)                         # 换和弦前一点点弹的音算新和弦
    shape = SHAPES[c["chord"]] if c else [None] * 6
    exact = [s for s in range(6) if shape[s] is not None and OPEN[s] + shape[s] == n["pitch"]]
    if exact:
        n["string"], n["fret"] = exact[0], shape[exact[0]]
    else:                                               # 指法里没有这个音：找能按到它、离当前指法最近的弦
        cand = [(abs((n["pitch"] - OPEN[s]) - (shape[s] or 0)) + (3 if shape[s] is None else 0) + 0.1 * (n["pitch"] - OPEN[s]), s)   # 同样近选低把位
                for s in range(6) if 0 <= n["pitch"] - OPEN[s] <= 8]
        s = min(cand)[1]; n["string"], n["fret"] = s, n["pitch"] - OPEN[s]
    n["extra"] = shape[n["string"]] != n["fret"]        # 不在指法里的按弦，临时显示一个点

GSCALE = (GX1 - GX0) / (1 - 2 ** (-(NFRETS + 0.3) / 12))
FX = [GX0 + GSCALE * (1 - 2 ** (-k / 12)) for k in range(NFRETS + 1)]
BRIDGE_X = GX0 + GSCALE                                 # 琴桥在画面外（右边）
GY0 = GYC - GNH / 2
SY = [GY0 + 22 + i * (GNH - 44) / 5 for i in range(6)]   # 屏幕上从上到下：高音 e … 低音 E
def string_y(s): return SY[5 - s]
def fret_x(f): return FX[f - 1] + (FX[f] - FX[f - 1]) * 0.62
STR_W = [3.6, 3.0, 2.4, 1.8, 1.4, 1.0]                  # 低音 E → 高音 e

# 每根弦每一帧的亮度包络（拨弦：起音 20 ms 顶上去，再按约 0.5 秒衰减）
NF_TOTAL = int(61.0 * FPS) + 2
ENV = np.zeros((NF_TOTAL, 6), np.float32)
FRET_NOW = np.full((NF_TOTAL, 6), -1, np.int16)         # 那根弦最近一次被拨时按在第几品（0 = 空弦）
EXTRA_ENV = np.zeros((NF_TOTAL, 6), np.float32)
tt = np.arange(NF_TOTAL) / FPS
for n in NOTES:
    dt = tt - n["t"]
    e = np.where(dt >= 0, np.minimum(1.0, dt / 0.02 + 1e-9) * np.exp(-np.maximum(dt, 0) / 0.5), 0.0) * (0.55 + 0.45 * n["vel"] / 127)
    s = n["string"]
    newer = (dt >= 0)
    FRET_NOW[newer, s] = n["fret"]
    ENV[:, s] = np.maximum(ENV[:, s], e)
    if n["extra"]: EXTRA_ENV[:, s] = np.maximum(EXTRA_ENV[:, s], e)

# ---------- 音频：响度（暖光呼吸）----------
y, sr = librosa.load(AUDIO.with_suffix(".wav"), sr=22050, mono=True)
DUR = len(y) / sr
NF = int(DUR * FPS)
rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=sr // FPS)[0]
rms = np.clip(rms / np.percentile(rms, 95), 0, 1.2)
level = np.zeros_like(rms)
for i in range(len(rms)):
    p = level[i - 1] if i else rms[0]
    level[i] = p + (rms[i] - p) * (0.4 if rms[i] > p else 0.05)

# ---------- 静态图层 ----------
src = Image.open(BG).convert("RGB")
_sc = max(W / src.width, H / src.height) * ZOOM_MAX
BASE = src.resize((math.ceil(src.width * _sc), math.ceil(src.height * _sc)), Image.LANCZOS)
BASE_M = min(BASE.width / W, BASE.height / H)

def rgba(arr_a, rgb):
    return Image.fromarray(np.dstack([np.full((H, W), v, np.uint8) for v in rgb] + [arr_a.astype(np.uint8)]), "RGBA")
yy = np.arange(H, dtype=np.float32)[:, None] * np.ones((1, W), np.float32)
LYR_SHADE = rgba((0.10 + 0.48 * np.exp(-((yy - CY) / 380) ** 2)) * 255, (12, 8, 6))
pm = Image.new("L", (W, H), 0); ImageDraw.Draw(pm).rounded_rectangle(PAD_BOX, 40, fill=255)
PAD_M = pm.filter(ImageFilter.GaussianBlur(PAD_FEATHER))
PR0, PR1 = 1000, 1700                                   # 底的羽化范围都在这几行里，只模糊这一段
PAD_M_CROP = PAD_M.crop((0, PR0, W, PR1))
PAD_TINT = rgba(np.asarray(PAD_M, np.float32) * PANEL_A / 255, (18, 12, 9))
xx = np.arange(W, dtype=np.float32)[None, :] * np.ones((H, 1), np.float32)
WARM = np.exp(-(((xx - 600) / 700) ** 2 + ((yy - 560) / 800) ** 2))
WARM_RGBA = [rgba(WARM * a, (255, 170, 90)) for a in np.linspace(0, 60, 8)]
nrng = np.random.default_rng(3)
GRAIN = []
for _ in range(6):
    n_ = nrng.normal(128, 60, (H // 2, W // 2)).clip(0, 255).astype(np.uint8)
    GRAIN.append(Image.fromarray(np.dstack([n_, n_, n_, np.full_like(n_, 10)]), "RGBA").resize((W, H), Image.NEAREST))
del yy, xx, WARM

def guitar_static():
    """指板、品丝、琴枕、品位点、不亮的琴弦：只画一次。"""
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    nw = int(GX1 - GX0) + 40
    na = np.zeros((GNH, nw, 4), np.uint8)
    g = np.linspace(0, 1, GNH)[:, None]
    na[..., 0] = (52 + 22 * np.sin(g * math.pi)).astype(np.uint8)
    na[..., 1] = (32 + 14 * np.sin(g * math.pi)).astype(np.uint8)
    na[..., 2] = (22 + 8 * np.sin(g * math.pi)).astype(np.uint8)
    rng = np.random.default_rng(2)
    streak = rng.normal(0, 1, (GNH, 1)) * np.ones((1, nw))
    streak = np.array(Image.fromarray(((streak * 9) + 128).clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur((12, 0.6))), np.float32) - 128
    for c in range(3): na[..., c] = np.clip(na[..., c] + streak * 0.6, 0, 255)
    neck = Image.fromarray(na, "RGBA")
    mask = Image.new("L", neck.size, 0); ImageDraw.Draw(mask).rounded_rectangle([0, 0, nw - 1, GNH - 1], 10, fill=int(255 * 0.92))
    neck.putalpha(mask)
    sh = Image.new("RGBA", (nw + 80, GNH + 80), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle([40, 48, nw + 40, GNH + 48], 14, fill=(0, 0, 0, 150))
    lay.alpha_composite(sh.filter(ImageFilter.GaussianBlur(16)), (GX0 - 40, int(GY0) - 40))
    lay.alpha_composite(neck, (GX0, int(GY0)))
    d = ImageDraw.Draw(lay)
    d.rectangle([GX0 - 4, GY0, GX0 + 10, GY0 + GNH], fill=(236, 226, 204, 255))
    for k in range(1, NFRETS + 1):
        d.rectangle([FX[k] - 2, GY0 + 2, FX[k] + 2, GY0 + GNH - 2], fill=(196, 188, 176, 230))
    for k in (3, 5, 7, 9):
        cx = (FX[k - 1] + FX[k]) / 2
        d.ellipse([cx - 9, GYC - 9, cx + 9, GYC + 9], fill=(214, 204, 186, 120))
    for s in range(6):
        d.line([(GX0, string_y(s)), (W + 40, string_y(s))], fill=(214, 206, 196, 210), width=max(1, round(STR_W[s])))
    return lay
GUITAR_STATIC = guitar_static()
GBAND0, GBAND1 = int(GY0) - 40, int(GY0 + GNH) + 40     # 拨弦光效只画在这一条里

def background(t):
    z = 1 + (ZOOM_MAX - 1) * (t / DUR)
    cw, ch = W * BASE_M / z, H * BASE_M / z
    u = t / DUR
    cx = BASE.width / 2 + (BASE.width - cw) / 2 * 0.25 * u
    cy = BASE.height / 2 - (BASE.height - ch) / 2 * 0.2 * u
    return BASE.resize((W, H), Image.BICUBIC, box=(cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2)).convert("RGBA")

def spaced_width(text, font, track):
    return sum(font.getlength(c) for c in text) + track * (len(text) - 1)

def pos(t):
    p = -1.0
    for k, L in enumerate(LINES):
        u = (t - L["show"]) / SCROLL
        if u <= 0: break
        p = k - 1 + (u * u * (3 - 2 * u) if u < 1 else 1.0)
    return p

def offset_y(d):
    return CY + math.copysign(STEP * abs(d) + EXTRA * min(1.0, abs(d)), d)

def ease(u): u = min(1.0, max(0.0, u)); return u * u * (3 - 2 * u)

# ---------- 文字（标题、歌词轮播、结尾）----------
def text_layer(t):
    txt = Image.new("RGBA", (W, SPLIT), (0, 0, 0, 0)); td = ImageDraw.Draw(txt)
    ta = min(1.0, t / 1.2)
    title = "願愛無憂"; x = (W - spaced_width(title, F_TITLE, 20)) / 2
    for c in title:
        td.text((x, 190), c, font=F_TITLE, fill=(255, 238, 212, int(235 * ta))); x += F_TITLE.getlength(c) + 20
    la = min(1.0, max(0.0, (t - 0.6) / 0.8)) * min(1.0, max(0.0, (END_CARD + 0.5 - t) / 0.5))
    p = pos(t)
    if la > 0:
        for li, L in enumerate(LINES):
            dd = li - p
            if abs(dd) > 2.8: continue
            near = max(0.0, 1 - abs(dd))
            a = la * min(1.0, max(0.0, (2.8 - abs(dd)) / 0.8)) * (0.62 * (1 - near) + near) * (0.7 if abs(dd) > 1.5 else 1)
            size = (SIZE_FAR + (SIZE_CUR - SIZE_FAR) * near) * (1.08 if L["chorus"] else 1.0)
            font = lyr_font(size, L["chorus"] or near > 0.5)
            track = size * (0.14 if L["chorus"] else 0.08)
            gap = size * 0.6 if L["chorus"] else 0
            text = L["text"]
            x = (W - spaced_width(text, font, track) - gap) / 2
            asc, desc = font.getmetrics()
            ytop = offset_y(dd) - (asc + desc) / 2
            xs = []
            for ci, c in enumerate(text):
                xs.append(x)
                sung = min(1.0, max(0.0, (t - L["char_t"][ci]) / 0.12))
                lit = 1.0 - near * 0.32 * (1 - sung)
                col = (int(255 * lit + 225 * (1 - lit)), int(238 * lit + 218 * (1 - lit)), int(208 * lit + 205 * (1 - lit)))
                td.text((x, ytop), c, font=font, fill=col + (int(255 * a * (0.62 + 0.38 * lit)),))
                x += font.getlength(c) + track + (gap if L["chorus"] and ci == 3 else 0)
            ca = a * min(1.0, max(0.0, (near - 0.35) / 0.5))
            if ca > 0 and L["chords"]:
                cxs, cx_min = [], -1e9
                for ch in L["chords"]:
                    cx = max(x + 6 if ch["after"] else xs[ch["ci"]] + 2, cx_min)
                    cxs.append(cx); cx_min = cx + F_CHORD.getlength(ch["name"]) + 14
                lim = CHORD_RIGHT
                for i in range(len(cxs) - 1, -1, -1):
                    cxs[i] = min(cxs[i], lim - F_CHORD.getlength(L["chords"][i]["name"])); lim = cxs[i] - 10
                for ch, cx in zip(L["chords"], cxs):
                    on = min(1.0, max(0.0, (t - ch["t"]) / 0.15))
                    nxt = [c2["t"] for c2 in CHORDS if c2["t"] > ch["t"]]
                    sounding = on * (1.0 if not nxt or t < nxt[0] else 0.0)
                    al = ca * (0.42 + 0.3 * on + 0.28 * sounding)
                    col = (int(232 + 23 * sounding), int(196 + 20 * sounding), int(128 + 30 * sounding))
                    td.text((cx, ytop - 44), ch["name"], font=F_CHORD, fill=col + (int(255 * al),))
    if t >= END_CARD:
        ea = min(1.0, (t - END_CARD) / 0.7)
        l1, l2 = "你还想听哪首歌的不插电版？", "评论区告诉我"
        td.text(((W - F_END.getlength(l1)) / 2, CY - 50), l1, font=F_END, fill=(255, 236, 205, int(240 * ea)))
        td.text(((W - F_END2.getlength(l2)) / 2, CY + 40), l2, font=F_END2, fill=(235, 215, 190, int(200 * ea)))
    return txt

# ---------- 吉他（每帧）----------
def chord_pair(t):
    """(上一个和弦, 当前和弦, 切换进度 0→1)"""
    prev = cur = None
    for c in CHORDS:
        if c["t"] <= t: prev, cur = cur, c
    if cur is None: return None, CHORDS[0], 0.0 if t < CHORDS[0]["t"] - 0.15 else 1.0
    return prev, cur, ease((t - cur["t"]) / 0.14)

def guitar_dynamic(img, t, k):
    prev, cur, u = chord_pair(t)
    band = Image.new("RGBA", (W, GBAND1 - GBAND0), (0, 0, 0, 0))
    glow = Image.new("RGBA", band.size, (0, 0, 0, 0))
    bd, gd = ImageDraw.Draw(band), ImageDraw.Draw(glow)
    oy = -GBAND0
    env = ENV[min(k, NF_TOTAL - 1)]
    frets = FRET_NOW[min(k, NF_TOTAL - 1)]
    for s in range(6):                                  # 被拨的弦：从按弦处到琴桥振动、发光
        e = float(env[s])
        if e < 0.03: continue
        f = max(0, int(frets[s]))
        xs = GX0 + 8 if f == 0 else FX[f] - 4
        amp = 3.2 * e
        ph = 2 * math.pi * (5.5 + 0.9 * s) * t + s
        pts = []
        for x in np.linspace(xs, W + 40, 120):
            yv = string_y(s) + oy + amp * math.sin(math.pi * (x - xs) / (BRIDGE_X - xs)) * math.sin(ph)
            pts.append((x, yv))
        w = max(1, round(STR_W[s]))
        gd.line(pts, fill=(255, 190, 95, int(255 * min(1.0, 1.3 * e))), width=int(STR_W[s] * 4) + 8)
        bd.line(pts, fill=(255, 224, 150, int(255 * min(1.0, 0.45 + e))), width=w + 1)
    gl = glow.filter(ImageFilter.GaussianBlur(8))
    img.alpha_composite(gl, (0, GBAND0)); img.alpha_composite(gl, (0, GBAND0))
    img.alpha_composite(band, (0, GBAND0))

    dots = Image.new("RGBA", band.size, (0, 0, 0, 0)); dg = Image.new("RGBA", band.size, (0, 0, 0, 0))
    dd, ddg = ImageDraw.Draw(dots), ImageDraw.Draw(dg)
    marks = Image.new("RGBA", (GX0, band.size[1]), (0, 0, 0, 0)); md = ImageDraw.Draw(marks)
    for c, a in ((prev, 1 - u), (cur, u)):              # 指法：旧和弦淡出、新和弦淡入
        if c is None or a <= 0.01: continue
        shape = SHAPES[c["chord"]]
        for s in range(6):
            f = shape[s]; ys = string_y(s) + oy
            if f is None:
                md.text((GX0 - 48, ys - 17), "×", font=F_SMALL, fill=(220, 200, 180, int(170 * a)))
            elif f == 0:
                md.ellipse([GX0 - 44, ys - 10, GX0 - 24, ys + 10], outline=(240, 220, 190, int(200 * a)), width=2)
            else:
                pulse = float(env[s]) if c is cur and int(frets[s]) == f else 0.0
                r = 17 * (1 + 0.18 * pulse); cx = fret_x(f)
                ddg.ellipse([cx - 22 - 6 * pulse, ys - 22 - 6 * pulse, cx + 22 + 6 * pulse, ys + 22 + 6 * pulse],
                            fill=(255, 196, 110, int((150 + 90 * pulse) * a)))
                dd.ellipse([cx - r, ys - r, cx + r, ys + r], fill=(250, 214, 150, int(255 * a)), outline=(255, 240, 210, int(255 * a)), width=2)
    ex = EXTRA_ENV[min(k, NF_TOTAL - 1)]
    extra = Image.new("RGBA", band.size, (0, 0, 0, 0)); xd = ImageDraw.Draw(extra)
    cur_shape = SHAPES[cur["chord"]] if cur else [None] * 6
    for s in range(6):                                  # 指法以外临时按的音：一闪而过的小点（单独一层，不盖住指法点）
        if ex[s] > 0.05 and frets[s] > 0 and frets[s] != (cur_shape[s] or 0):
            cx, ys = fret_x(int(frets[s])), string_y(s) + oy; r = 13
            xd.ellipse([cx - r, ys - r, cx + r, ys + r], fill=(250, 214, 150, int(230 * ex[s])))
    img.alpha_composite(dg.filter(ImageFilter.GaussianBlur(10)), (0, GBAND0))
    img.alpha_composite(dots, (0, GBAND0))
    img.alpha_composite(extra, (0, GBAND0))
    img.alpha_composite(marks, (0, GBAND0))

    # 左上角：当前和弦大字（切换时上移淡入）+ 这一段的和弦走向
    d = ImageDraw.Draw(img)
    for c, a, dy in ((prev, max(0.0, 1 - 2.2 * u), -14 * u), (cur, ease((u - 0.35) / 0.65), 14 * (1 - u))):   # 旧字先退、新字再进
        if c is None or a <= 0.01: continue
        d.text((90, SPLIT + 22 + dy), c["chord"], font=F_CHORD_BIG, fill=(255, 222, 165, int(245 * a)))
    prog = ["C", "G/B", "Am", "F"] if t >= CHORUS_T else ["C", "G", "Am", "Fmaj7"]
    px = 90 + F_CHORD_BIG.getlength("Fmaj7") + 40          # 走向排在最宽的和弦名后面，不会被压住
    for p_ in prog:
        on = cur is not None and p_ == cur["chord"] and t >= cur["t"] - 0.15
        d.text((px, SPLIT + 52), p_, font=F_CHORD, fill=(255, 222, 165, 240) if on else (226, 206, 176, 110))
        px += F_CHORD.getlength(p_) + 46

# ---------- 每一帧 ----------
def frame(k):
    t = k / FPS
    img = background(t)
    img.alpha_composite(WARM_RGBA[int(round(min(float(level[min(k, len(level) - 1)]), 1.0) * 7))])
    img.alpha_composite(LYR_SHADE)
    crop = img.crop((0, PR0, W, PR1))
    img.paste(Image.composite(crop.filter(ImageFilter.GaussianBlur(22)), crop, PAD_M_CROP), (0, PR0))
    img.alpha_composite(PAD_TINT)
    img.alpha_composite(GUITAR_STATIC)
    guitar_dynamic(img, t, k)

    txt = text_layer(t)
    a_ = txt.getchannel("A")
    sh = Image.merge("RGBA", (Image.new("L", txt.size, 10), Image.new("L", txt.size, 6), Image.new("L", txt.size, 4),
                              a_.point(lambda v: int(v * 0.85)))).filter(ImageFilter.GaussianBlur(7))
    img.alpha_composite(sh, (0, 3))
    img.alpha_composite(Image.merge("RGBA", (*txt.split()[:3], a_.point(lambda v: int(v * 0.35)))).filter(ImageFilter.GaussianBlur(12)))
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
