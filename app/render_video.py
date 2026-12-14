#!/usr/bin/env python3
"""編集画面で保存したフォーメーション JSON と動画から、縦型の完成動画(MP4)を作る。

レイアウトは Maestro の完成動画に合わせる: 上に練習動画（横幅1080）、その下にフォーメーション図。
使い方: python3 render_video.py 動画.mp4 フォーメーション.json 出力.mp4 [--track-dir <追跡と床.json の場所>] [--kp <体の点.npz>] [--free-blend 0.5]
一人だけ動ける（JSON の free）の人は、動ける間だけ映像の足元を追う（free_mover.py。--track-dir が無いと形の点のまま）。
"""
import argparse, json, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from common import open  # Windows でも UTF-8 で読み書きする
import free_mover as fp

_ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_ap.add_argument("src"); _ap.add_argument("data"); _ap.add_argument("out")
_ap.add_argument("--track-dir", help="{名前}_追跡.json と 床.json の場所（一人だけ動ける人の足元に使う）")
_ap.add_argument("--kp", help="体の点.npz（足が隠れた枠の靴底に使う。無ければその枠は使わず前後を結ぶ）")
_ap.add_argument("--free-blend", type=float, default=0.5, help="動ける区間の境目で 形の点 ↔ 足元 を混ぜる秒数")
_a = _ap.parse_args()
src, data_path, out_path = _a.src, _a.data, _a.out
D = json.load(open(data_path))
V = D.get("video", {})
ct, cb, flip = int(V.get("cropTop", 0)), int(V.get("cropBottom", 0)), bool(V.get("flip", False))

probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                            "stream=width,height,r_frame_rate:format=duration", "-of", "json", src]))
st = probe["streams"][0]
vw, vh = st["width"], st["height"]
num, den = map(int, st["r_frame_rate"].split("/"))
fps = num / den
dur = float(probe["format"]["duration"])
nfr = int(round(dur * fps))

OW, OH = 1080, 1920
top_h = int(round(OW * (vh - ct - cb) / vw / 2) * 2)
COLS, ROWS = 17, 12
PW, GH = 760, 540           # 図の幅と、マス目部分の高さ
PH = 720                    # 図全体（数字・舞台裏・時刻表示を含む）の高さ
CW, CH = PW / COLS, GH / ROWS
PX, PY = (OW - PW) // 2, top_h + 4

from common import font, emoji_font
f_num = font(19); f_lab = font(21); f_badge = font(13)
efont = emoji_font(109)
f_txt = font(22)

R = int(CW * 0.38)
icons = {}
# 2026-12-09 使用者: 絵文字なし（JSON の icon = "initial"）か絵文字が空の人は、丸に名前の頭文字。頭文字が同じ人は見分けがつくまで文字を足す
USE_EMOJI = D.get("icon") != "initial"
_ch = {d["id"]: list((d.get("name") or "?").strip() or "?") for d in D["dancers"]}
INITIAL = {}
for i_, c_ in _ch.items():
    n_ = 1
    while n_ < len(c_) and any(j_ != i_ and c2[:n_] == c_[:n_] for j_, c2 in _ch.items()): n_ += 1
    INITIAL[i_] = "".join(c_[:n_])
f_ini = {n: font(int(R * (1.1 if n <= 1 else 0.78 if n == 2 else 0.58))) for n in (1, 2, 3, 4, 5, 6)}
for d in D["dancers"]:
    ic = Image.new("RGBA", (2 * R + 6, 2 * R + 6), (0, 0, 0, 0))
    g = ImageDraw.Draw(ic)
    g.ellipse((3, 5, 2 * R + 3, 2 * R + 5), fill=(0, 0, 0, 90))
    g.ellipse((2, 2, 2 * R + 2, 2 * R + 2), fill=(240, 240, 244, 255), outline=(200, 200, 210, 255))
    if not (USE_EMOJI and (d.get("emoji") or "").strip()):
        t_ = INITIAL[d["id"]]; ImageDraw.Draw(ic).text((R + 2, R + 2), t_, font=f_ini[min(len(t_), 6)], fill=(30, 30, 30), anchor="mm")
        icons[d["id"]] = ic; continue
    em = Image.new("RGBA", (260, 140), (0, 0, 0, 0))
    if efont is not None:
        ImageDraw.Draw(em).text((4, 4), d["emoji"], font=efont, embedded_color=True)
    if em.getbbox():
        em = em.crop(em.getbbox()); sz = int(R * 1.25); em.thumbnail((sz, sz), Image.LANCZOS)
        ic.alpha_composite(em, (R + 2 - em.width // 2, R + 2 - em.height // 2))
    else:  # 絵文字でない文字(例: V)
        ImageDraw.Draw(ic).text((R + 2, R + 2), d["emoji"], font=f_txt, fill=(30, 30, 30), anchor="mm")
    icons[d["id"]] = ic

F = sorted(D["formations"], key=lambda f: f["start"])


FREE = None
if D.get("free"):
    if _a.track_dir:
        FREE = fp.FreeFeet(D, _a.track_dir, kp_path=_a.kp, blend=_a.free_blend)
    else:
        print("  一人だけ動ける（free）があるが --track-dir が無いので、形の点のまま描く")


def positions(t):
    return fp.positions(D, F, t, FREE)


# 静的な背景
bg = Image.new("RGBA", (PW, PH), (0, 0, 0, 255))
g = ImageDraw.Draw(bg)
g.rounded_rectangle((0, 0, PW - 1, GH), 14, fill=(61, 66, 98))
g.rectangle((2 * CW, 2 * CH, 15 * CW, 10 * CH), fill=(28, 33, 64))
for i in range(1, COLS): g.line((i * CW, 2, i * CW, GH - 2), fill=(86, 92, 126))
for j in range(1, ROWS): g.line((2, j * CH, PW - 3, j * CH), fill=(86, 92, 126))
g.rounded_rectangle((1, 1, PW - 2, GH - 1), 14, outline=(222, 62, 56), width=3)
for x0, y0, x1, y1 in ((PW / 2, 0, PW / 2, 8), (PW / 2, GH - 8, PW / 2, GH + 8), (0, GH / 2, 8, GH / 2), (PW - 9, GH / 2, PW - 1, GH / 2)):
    g.line((x0, y0, x1, y1), fill=(222, 62, 56), width=2)
for k in range(COLS):
    g.text(((k + .5) * CW, GH + 31), str(abs(k - 8)), font=f_num, fill=(105, 105, 112), anchor="mm")
g.text((PW / 2, GH + 64), "舞台裏", font=f_lab, fill=(110, 110, 118), anchor="mm")
TLY = GH + 112
g.rectangle((0, TLY - 22, PW, PH), fill=(22, 22, 24))


def panel(t):
    im = bg.copy(); d = ImageDraw.Draw(im)
    for s in range(int(t - 7), int(t + 8)):
        if s < 0 or s > dur: continue
        x = PW / 2 + (s - t) * 55
        if x < 4 or x > PW - 4: continue
        d.line((x, TLY + (10 if s % 5 == 0 else 20), x, TLY + 32), fill=(90, 90, 98))
        if s % 5 == 0:
            d.text((x, TLY + 46), f"{s // 60}:{s % 60:02d}", font=f_badge, fill=(90, 90, 98), anchor="mm")
    d.line((PW / 2, TLY, PW / 2, TLY + 56), fill=(235, 235, 240), width=2)
    lab = f"{int(t) // 60}:{int(t) % 60:02d}"
    d.rounded_rectangle((PW / 2 - 22, TLY - 20, PW / 2 + 22, TLY - 1), 4, fill=(222, 50, 50))
    d.text((PW / 2, TLY - 10), lab, font=f_badge, fill=(255, 255, 255), anchor="mm")
    P = positions(t)
    for k, (x, y, al) in sorted(P.items(), key=lambda kv: kv[1][1]):
        x = min(max(x, -8.2), 8.2); y = min(max(y, -5.7), 5.7)
        px, py = (x + COLS / 2) * CW, (y + ROWS / 2) * CH
        ic = icons[k]
        if al < 1:
            ic = ic.copy(); ic.putalpha(ic.getchannel("A").point(lambda v: int(v * al)))
        im.alpha_composite(ic, (int(px - R - 2), int(py - R - 2)))
    return im


vf = f"[0:v]crop={vw}:{vh - ct - cb}:0:{ct}" + (",hflip" if flip else "") + f",scale={OW}:{top_h},setsar=1[top];" \
     f"color=c=black:s={OW}x{OH}:r={num}/{den}[bg];[bg][top]overlay=0:0:shortest=1[a];" \
     f"[1:v]format=rgba[p];[a][p]overlay={PX}:{PY}:format=auto,format=yuv420p[v]"
cmd = ["ffmpeg", "-v", "error", "-y", "-i", src,
       "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{PW}x{PH}", "-r", f"{num}/{den}", "-i", "-",
       "-filter_complex", vf, "-map", "[v]", "-map", "0:a?", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
       "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-movflags", "+faststart", "-shortest", out_path]
p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
for i in range(nfr):
    p.stdin.write(panel(i / fps).tobytes())
    if i % 500 == 0:
        print(f"{i}/{nfr}", flush=True)
p.stdin.close(); p.wait()
print("完成:", out_path)
