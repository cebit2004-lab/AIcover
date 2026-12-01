#!/usr/bin/env python3
"""版面样图（静态，不出视频）：上 60% 标题 + 歌词轮播，下面是乐器示意（吉他指板 / 钢琴键盘）。

版面规则：歌曲的主乐器是吉他就用吉他界面，主乐器是钢琴就用钢琴界面。
乐器背后垫一块模糊压暗的底，上下羽化回原图；乐器下方（抖音文案区）是正常底图。

两种版式（都保留，在抖音 app 上实测后再定）：
  full   铺满版：乐器横向铺满整个画面宽度。右侧点赞/收藏按钮下面只放不动的部分
         （吉他是第 10 品以后的品丝和琴弦，钢琴是 A5 以上的高音键），按弦点、按下的键都在左边
  inset  留边版：乐器左右留空，整个乐器收在右侧按钮栏左边（吉他 0–7 品，钢琴 C3–C5 两个八度）

用法：venv/bin/python -I 抖音/願愛無憂/layout_mock.py OUT_DIR [full|inset]   （默认 full）
输出：mock_guitar.png、mock_piano.png，以及叠了抖音界面遮挡区的 *_douyin.png
"""
import json, math, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
VARIANT = sys.argv[2] if len(sys.argv) > 2 else "full"
W, H = 1080, 1920
SPLIT = int(H * 0.60)                 # 上下分界：1152
UI_BOTTOM = int(H * 0.78)             # 抖音底部文案/标题大约从这里开始盖住画面
LAYOUTS = {   # 两种版式的几何参数
    "full": dict(pad=(-200, 1185, W + 200, 1480),          # 乐器背后那块底的范围（羽化前）
                 g_x=(80, W + 10), g_frets=11,             # 吉他：琴枕 x、指板右端 x（伸出画面）、画到第几品
                 p_x=(0, W), p_range=(48, 84)),            # 钢琴：键盘左右 x、音域 C3–C6
    "inset": dict(pad=(40, 1185, 960, 1480),
                  g_x=(140, 880), g_frets=7,
                  p_x=(80, 920), p_range=(48, 72)),        # C3–C5
}
LY = LAYOUTS[VARIANT]
PAD_BOX = LY["pad"]
PAD_FEATHER = 55                      # 四边往外羽化的程度（高斯模糊半径，越大过渡越长）
PANEL_A = 170                         # 底最深处的压暗程度（0–255）
SONG = "/System/Library/Fonts/Supplemental/Songti.ttc"
HEI = "/System/Library/Fonts/STHeiti Light.ttc"
F_TITLE = ImageFont.truetype(SONG, 92, index=2)
F_CUR = ImageFont.truetype(SONG, 72, index=1)
F_FAR = ImageFont.truetype(SONG, 46, index=6)
F_CHORD = ImageFont.truetype("/System/Library/Fonts/Supplemental/Georgia Italic.ttf", 34)
F_CHORD_BIG = ImageFont.truetype("/System/Library/Fonts/Supplemental/Georgia Italic.ttf", 64)
F_SMALL = ImageFont.truetype(HEI, 26, index=1)
F_UI = ImageFont.truetype(HEI, 34, index=1)

LINES = json.load(open(HERE / "lyrics.json"))
CUR = 5                                # 样图停在第 6 行「不要怀疑懵懂的双眼」，唱到第 4 个字，和弦 Am
SUNG = 4
CHORD_NOW = "Am"

# ---------- 背景：整张图铺满，乐器背后垫一块模糊压暗的底 ----------
src = Image.open(HERE / "背景.jpg").convert("RGB")
sc = max(W / src.width, H / src.height)
bg = src.resize((math.ceil(src.width * sc), math.ceil(src.height * sc)), Image.LANCZOS)
bg = bg.crop(((bg.width - W) // 2, (bg.height - H) // 2, (bg.width - W) // 2 + W, (bg.height - H) // 2 + H)).convert("RGBA")

def base():
    img = bg.copy()
    yy = np.arange(H, dtype=np.float32)[:, None] * np.ones((1, W), np.float32)
    band = np.exp(-((yy - 700) / 380) ** 2)                       # 歌词区暗带
    dim = 0.10 + 0.48 * band
    img.alpha_composite(Image.fromarray(np.dstack([np.full((H, W), 12, np.uint8), np.full((H, W), 8, np.uint8),
                                                   np.full((H, W), 6, np.uint8), (dim * 255).astype(np.uint8)]), "RGBA"))
    # 乐器背后的底：圆角矩形，模糊 + 压暗，四边向外羽化回到原图（铺满版左右伸出画面，只看得到上下羽化）
    pm = Image.new("L", (W, H), 0)
    ImageDraw.Draw(pm).rounded_rectangle(PAD_BOX, 40, fill=255)
    m = np.asarray(pm.filter(ImageFilter.GaussianBlur(PAD_FEATHER)), np.float32) / 255
    blur = img.filter(ImageFilter.GaussianBlur(22))
    img = Image.composite(blur, img, Image.fromarray((m * 255).astype(np.uint8), "L"))
    img.alpha_composite(Image.fromarray(np.dstack([np.full((H, W), 18, np.uint8), np.full((H, W), 12, np.uint8),
                                                   np.full((H, W), 9, np.uint8), (m * PANEL_A).astype(np.uint8)]), "RGBA"))
    return img

def spaced(d, text, font, y, track, fill, cx=W / 2):
    tw = sum(font.getlength(c) for c in text) + track * (len(text) - 1)
    x = cx - tw / 2; xs = []
    for c in text:
        xs.append(x); d.text((x, y), c, font=font, fill=fill); x += font.getlength(c) + track
    return xs, x

def shadowed(img, draw_fn):
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0)); draw_fn(ImageDraw.Draw(lay))
    a = lay.getchannel("A")
    sh = Image.merge("RGBA", (Image.new("L", (W, H), 8), Image.new("L", (W, H), 5), Image.new("L", (W, H), 3),
                              a.point(lambda v: int(v * 0.85)))).filter(ImageFilter.GaussianBlur(7))
    img.alpha_composite(sh, (0, 3)); img.alpha_composite(lay)

def top_part(img):
    def draw(d):
        spaced(d, "願愛無憂", F_TITLE, 190, 20, (255, 238, 212, 240))
        cy = 700
        for off in (-2, -1, 1, 2):                                   # 上下各两行
            L = LINES[CUR + off]; y = cy + off * 112 + (30 if off > 0 else -30) - 26
            spaced(d, L["text"], F_FAR, y, 4, (236, 226, 210, 160 if abs(off) == 1 else 95))
        L = LINES[CUR]
        xs, _ = spaced(d, L["text"], F_CUR, cy - 40, 6, (255, 240, 210, 255))
        for i, c in enumerate(L["text"]):                            # 没唱到的字稍暗（覆盖重画）
            if i >= SUNG: d.text((xs[i], cy - 40), c, font=F_CUR, fill=(205, 196, 184, 255))
        for name, ci in (("C", 0), ("G", 2), ("Am", 4), ("Fmaj7", 8)):
            on = name == CHORD_NOW
            d.text((xs[ci] + 2, cy - 86), name, font=F_CHORD, fill=(255, 216, 158, 255) if on else (232, 196, 128, 150))
    shadowed(img, draw)

# ---------- 吉他指板（演奏者俯视，高音 e 弦在上，和六线谱一致）----------
GUITAR_SHAPES = {"C": [None, 3, 2, 0, 1, 0], "G": [3, 2, 0, 0, 0, 3], "Am": [None, 0, 2, 2, 1, 0],
                 "Fmaj7": [None, None, 3, 2, 1, 0], "G/B": [None, 2, None, 0, 0, 3]}   # 低音 E → 高音 e
def guitar(img, plucked=(1, 3)):
    (x0, x1), yc, nh = LY["g_x"], 1345, 200                          # 琴枕 x、指板右端 x；中心高度，指板宽
    nf = LY["g_frets"]
    y0 = yc - nh / 2
    neck = Image.new("RGBA", (int(x1 - x0) + 40, nh), (0, 0, 0, 0))
    na = np.zeros((nh, neck.width, 4), np.uint8)
    g = np.linspace(0, 1, nh)[:, None]
    na[..., 0] = (52 + 22 * np.sin(g * math.pi)).astype(np.uint8)    # 玫瑰木：中间稍亮
    na[..., 1] = (32 + 14 * np.sin(g * math.pi)).astype(np.uint8)
    na[..., 2] = (22 + 8 * np.sin(g * math.pi)).astype(np.uint8)
    rng = np.random.default_rng(2)                                   # 木纹
    streak = rng.normal(0, 1, (nh, 1)) * np.ones((1, neck.width))
    streak = np.array(Image.fromarray(((streak * 9) + 128).clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur((12, 0.6))), np.float32) - 128
    for c in range(3): na[..., c] = np.clip(na[..., c] + streak * 0.6, 0, 255)
    na[..., 3] = 235
    neck = Image.fromarray(na, "RGBA")
    mask = Image.new("L", neck.size, 0); ImageDraw.Draw(mask).rounded_rectangle([0, 0, neck.width - 1, nh - 1], 10, fill=255)
    neck.putalpha(mask.point(lambda v: int(v * 0.92)))
    sh = Image.new("RGBA", (neck.width + 80, nh + 80), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle([40, 48, neck.width + 40, nh + 48], 14, fill=(0, 0, 0, 150))
    img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(16)), (x0 - 40, int(y0) - 40))
    img.alpha_composite(neck, (x0, int(y0)))
    d = ImageDraw.Draw(img)
    # 品丝：按十二平均律间距，画 0–nf 品（和弦按位都在 0–3 品，靠左）
    scale = (x1 - x0) / (1 - 2 ** (-(nf + 0.3) / 12))
    fx = [x0 + scale * (1 - 2 ** (-n / 12)) for n in range(0, nf + 1)]
    d.rectangle([x0 - 4, y0, x0 + 10, y0 + nh], fill=(236, 226, 204, 255))                 # 琴枕
    for n in range(1, nf + 1):
        d.rectangle([fx[n] - 2, y0 + 2, fx[n] + 2, y0 + nh - 2], fill=(196, 188, 176, 230))
    for n in [m for m in (3, 5, 7, 9) if m <= nf]:                   # 品位点
        cx = (fx[n - 1] + fx[n]) / 2
        d.ellipse([cx - 9, yc - 9, cx + 9, yc + 9], fill=(214, 204, 186, 120))
    sy = [y0 + 22 + i * (nh - 44) / 5 for i in range(6)]            # 0 = 高音 e（上）… 5 = 低音 E（下）
    shape = GUITAR_SHAPES[CHORD_NOW][::-1]                           # 换成高音 e 在前
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0)); gd = ImageDraw.Draw(glow)
    for i in range(6):
        w = [1, 1.4, 1.8, 2.4, 3.0, 3.6][i]
        lit = (5 - i) in plucked                                     # plucked 用低音 E=0 计
        col = (255, 226, 168, 255) if lit else (214, 206, 196, 210)
        if lit:
            pts = [(x, sy[i] + 2.2 * math.sin(math.pi * (x - x0) / (x1 - x0)) * math.sin(x / 9)) for x in np.linspace(x0, x1 + 30, 160)]
            gd.line(pts, fill=(255, 200, 120, 200), width=int(w * 3) + 4)
            d.line(pts, fill=col, width=max(1, round(w)))
        else:
            d.line([(x0, sy[i]), (x1 + 30, sy[i])], fill=col, width=max(1, round(w)))
        f = shape[i]
        if f is None:
            d.text((x0 - 48, sy[i] - 17), "×", font=F_SMALL, fill=(220, 200, 180, 170))
        elif f == 0:
            d.ellipse([x0 - 44, sy[i] - 10, x0 - 24, sy[i] + 10], outline=(240, 220, 190, 200), width=2)
    img.alpha_composite(glow.filter(ImageFilter.GaussianBlur(8)))
    d = ImageDraw.Draw(img)
    dots = Image.new("RGBA", (W, H), (0, 0, 0, 0)); dd = ImageDraw.Draw(dots)
    for i in range(6):                                               # 按弦的“手指”：金色圆点 + 光晕
        f = shape[i]
        if f:
            cx = fx[f - 1] + (fx[f] - fx[f - 1]) * 0.62
            dd.ellipse([cx - 22, sy[i] - 22, cx + 22, sy[i] + 22], fill=(255, 196, 110, 150))
    img.alpha_composite(dots.filter(ImageFilter.GaussianBlur(10)))
    for i in range(6):
        f = shape[i]
        if f:
            cx = fx[f - 1] + (fx[f] - fx[f - 1]) * 0.62
            d.ellipse([cx - 17, sy[i] - 17, cx + 17, sy[i] + 17], fill=(250, 214, 150, 255), outline=(255, 240, 210, 255), width=2)

# ---------- 钢琴 ----------
PIANO = {"C": [48, 60, 64, 67], "G": [55, 59, 62, 67], "Am": [57, 60, 64, 69], "Fmaj7": [53, 57, 60, 64]}   # 左手根音 + 右手三和弦
def piano(img):
    lo, hi = LY["p_range"]                                           # 和弦按键都在 C3–A4
    whites = [n for n in range(lo, hi + 1) if n % 12 in (0, 2, 4, 5, 7, 9, 11)]
    (x0, x1), ytop, kh = LY["p_x"], 1268, 222
    kw = (x1 - x0) / len(whites)
    pressed = set(PIANO[CHORD_NOW])
    sh = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle([x0 - 6, ytop + 10, x1 + 6, ytop + kh + 22], 10, fill=(0, 0, 0, 160))
    img.alpha_composite(sh.filter(ImageFilter.GaussianBlur(14)))
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0)); gd = ImageDraw.Draw(glow)
    d = ImageDraw.Draw(img)
    d.rectangle([x0 - 8, ytop - 16, x1 + 8, ytop], fill=(40, 26, 18, 235))                # 键盘上沿木条
    d.line([(x0 - 8, ytop - 1), (x1 + 8, ytop - 1)], fill=(150, 30, 30, 200), width=3)    # 红色毛毡
    pos = {}
    for i, n in enumerate(whites):
        xa = x0 + i * kw; pos[n] = xa
        on = n in pressed
        top = (255, 214, 150) if on else (246, 240, 228)
        botc = (232, 176, 104) if on else (214, 206, 192)
        key = Image.new("RGBA", (int(kw) - 2, kh), (0, 0, 0, 0)); kd = ImageDraw.Draw(key)
        for yy in range(kh):
            u = yy / kh
            c = tuple(int(top[j] * (1 - u ** 3) + botc[j] * u ** 3) for j in range(3))
            kd.line([(0, yy), (key.width, yy)], fill=c + (240,))
        img.alpha_composite(key, (int(xa) + 1, ytop + (4 if on else 0)))
        if on: gd.rounded_rectangle([xa + 2, ytop, xa + kw - 2, ytop + kh], 6, fill=(255, 190, 100, 170))
    img.alpha_composite(glow.filter(ImageFilter.GaussianBlur(16)))
    d = ImageDraw.Draw(img)
    for i in range(len(whites) + 1):
        d.line([(x0 + i * kw, ytop), (x0 + i * kw, ytop + kh)], fill=(120, 108, 96, 200), width=1)
    bw, bh = kw * 0.58, kh * 0.62
    for n in range(lo, hi + 1):
        if n % 12 in (1, 3, 6, 8, 10):
            xa = pos[n - 1] + kw - bw / 2
            on = n in pressed
            d.rounded_rectangle([xa, ytop, xa + bw, ytop + bh], 4, fill=(200, 140, 70, 255) if on else (26, 20, 18, 255))
            d.line([(xa + 4, ytop + 4), (xa + 4, ytop + bh - 10)], fill=(90, 80, 74, 160), width=2)

# ---------- 抖音界面遮挡示意 ----------
def douyin(img):
    o = img.copy(); lay = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    d.rectangle([0, 0, W, int(H * 0.08)], fill=(220, 40, 40, 90))
    d.rectangle([0, UI_BOTTOM, W, H], fill=(220, 40, 40, 90))
    d.rectangle([int(W * 0.87), int(H * 0.42), W, UI_BOTTOM], fill=(220, 40, 40, 90))
    d.text((24, 40), "顶部导航", font=F_UI, fill=(255, 255, 255, 230))
    d.text((24, UI_BOTTOM + 30), "@账号  作品标题 / 文案 / 话题 / 音乐（底部约 22%）", font=F_UI, fill=(255, 255, 255, 230))
    for i, s in enumerate(["头像", "点赞", "评论", "收藏", "分享"]):
        d.text((int(W * 0.885), int(H * 0.46) + i * 110), s, font=F_UI, fill=(255, 255, 255, 230))
    d.line([(0, SPLIT), (W, SPLIT)], fill=(80, 200, 255, 220), width=3)
    d.text((W - 300, SPLIT - 44), "60% / 40% 分界", font=F_UI, fill=(80, 200, 255, 255))
    o.alpha_composite(lay); return o

def chord_header(img, x0):
    """面板左上角：当前和弦大字 + 这一段的和弦走向（画在淡出层之外，不跟着变淡）。"""
    d = ImageDraw.Draw(img)
    d.text((x0, SPLIT + 22), CHORD_NOW, font=F_CHORD_BIG, fill=(255, 222, 165, 245))
    px = x0 + 150
    for p in ["C", "G", "Am", "Fmaj7"]:
        on = p == CHORD_NOW
        d.text((px, SPLIT + 52), p, font=F_CHORD, fill=(255, 222, 165, 240) if on else (226, 206, 176, 110))
        px += F_CHORD.getlength(p) + 46

for name, fn in (("guitar", guitar), ("piano", piano)):
    img = base(); top_part(img); fn(img); chord_header(img, 90)
    img.convert("RGB").save(OUT / f"mock_{name}.png")
    douyin(img).convert("RGB").save(OUT / f"mock_{name}_douyin.png")
print(f"{VARIANT} 版式样图写到", OUT)
