#!/usr/bin/env python3
"""补 Voice Changer 输出里的短断口（如粤语鼻音韵尾被转成的 30–50 ms 掉帧）。

用法: .venv/bin/python 伴奏编配/patch_gap.py 输入.wav 输出.wav 开始秒 结束秒 [开始秒 结束秒 ...]

做法：断口前一小段按基音周期向后循环延长，断口后一小段向前循环延长，
在两者最相似的位置用 8 ms 交叉淡化接上；断口两端各留 3 ms 淡入淡出与原音频衔接。
"""
import sys, numpy as np, soundfile as sf

def period(x, sr):
    ac = np.correlate(x, x, "full")[len(x) - 1:]
    lo, hi = int(sr / 500), int(sr / 70)
    return lo + int(np.argmax(ac[lo:hi]))

def extend(src, n):                       # 把整周期的 src 循环到长度 n
    return src[np.arange(n) % len(src)]

def patch(x, sr, g0, g1):
    a, b = int(g0 * sr), int(g1 * sr); n = b - a
    ctx = int(0.04 * sr)
    pre, post = x[a - ctx:a], x[b:b + ctx]
    p1, p2 = period(pre, sr), period(post, sr)
    k1, k2 = max(1, int(0.012 * sr) // p1), max(1, int(0.012 * sr) // p2)
    fwd = extend(x[a - k1 * p1:a], n)                     # 前面的周期往后接（相位连续）
    L = x[b:b + k2 * p2]
    bwd = L[(np.arange(n) - n) % len(L)]                  # 后面的周期往前接，末端和 x[b] 相位连续
    # 交叉淡化点：中间一半里两条波形最相似处
    xf = int(0.008 * sr); best, bi = -1e9, n // 2
    for i in range(n // 4, 3 * n // 4 - xf, 4):
        c = np.dot(fwd[i:i + xf], bwd[i:i + xf])
        if c > best: best, bi = c, i
    w = np.zeros(n); w[bi + xf:] = 1; w[bi:bi + xf] = 0.5 - 0.5 * np.cos(np.pi * np.arange(xf) / xf)
    fill = fwd * (1 - w) + bwd * w
    # 音量：从断口前的电平平滑过渡到断口后的电平
    r1, r2 = np.sqrt(np.mean(pre[-p1 * k1:] ** 2)), np.sqrt(np.mean(post[:p2 * k2] ** 2))
    tgt = np.linspace(r1, r2, n)
    seg = int(0.005 * sr)
    cur = np.sqrt(np.convolve(fill ** 2, np.ones(seg) / seg, "same")) + 1e-9
    fill *= np.clip(tgt / cur, 0.3, 3)
    e = int(0.003 * sr); fade = 0.5 - 0.5 * np.cos(np.pi * np.arange(e) / e)
    out = x.copy(); out[a:b] = fill
    out[a:a + e] = x[a:a + e] * (1 - fade) + fill[:e] * fade
    out[b - e:b] = fill[-e:] * (1 - fade) + x[b - e:b] * fade
    return out, p1, p2

if __name__ == "__main__":
    src, dst, *ts = sys.argv[1:]
    y, sr = sf.read(src); mono = y.ndim == 1
    Y = y[:, None] if mono else y
    for g0, g1 in zip(map(float, ts[::2]), map(float, ts[1::2])):
        chans = []
        for c in range(Y.shape[1]):
            o, p1, p2 = patch(Y[:, c], sr, g0, g1); chans.append(o)
        Y = np.stack(chans, 1)
        print(f"补 {g0:.3f}–{g1:.3f}s，前/后基音周期 {sr/p1:.0f}/{sr/p2:.0f} Hz")
    sf.write(dst, Y[:, 0] if mono else Y, sr, subtype="PCM_24")
