#!/usr/bin/env python3
"""床のマス（グリッド）を映像から自動で合わせる（製品 段階「4 床」、2026-12-05）。

使用者の決定: 新しい動画では床のマスをできるだけ自動で認識し、そのあと利用者が画面で調整する。人の直しは無い前提。
考え方は 床に合わせたHを作る.py と同じ（元のファイルは argparse が import 時に走るので、使う関数をここへ移した）:
1. 間引いたコマの中央値で「人のいない部屋」の画像を作る（定点カメラなので人だけ消える。CPU の ffmpeg）
2. 木の床らしさ（赤−青）の境目から床の端の直線を3本読む: 奥の壁・左の壁・右の壁（場所は決め打ちせず、床の領域の上の縁から探す）
3. カメラ（焦点距離 f・下向き・左右の向き・高さ・横と奥行きの位置）を、左右の壁 x=±部屋x、奥の壁 y=部屋奥、マスは床の上で正方形、で求める

■ 焦点距離（奥行きの縮み）の決め方
床の端3本（奥・左・右）だけでは焦点距離が決まらない: 奥の線が映像で真横なので横の消失点が無限遠になり、
「直交する2つの消失点」の式が使えない。どの焦点距離でも床の端には同じくらいよく合い（sample_song で 0.1px 以下）、奥行きの縮みだけが変わる。
試した決め方:
  (1) 縦の線（鏡・扉の縁）の消失点と床の奥行きの消失点の直交 f² = −(v2−c)·(v3−c)。c（光軸）を映像の中心と仮定する必要がある。
      sample_song では f≈1850px（横 55°）になり、使用者が確かめた H（f=820、横 99°）から6マス以上ずれた。上下に黒い帯があり
      映像が切り抜かれている（光軸が中心にない。f=820 なら光軸は v≈428）ためと考えられる → 参考の値として 自動 に残すだけにした。
  (2) 人の背の高さ: 足の位置と枠の高さの比はカメラの高さだけで決まり、焦点距離の情報を持たない（式で確かめた）→ 使えない。
  (3) 映像の下の端: 床の手前の端ではなく画面の端なので情報がない → 使えない。
  (4) 一般的な画角の見込み ← 採用。練習動画は部屋全体を入れるため広角（スマホの超広角・アクションカメラ）で撮ることが多い。
      既定は横の画角 100°（f = 幅/2 ÷ tan 50°）。ただしこの値は sample_song 1本（99°）を見て決めた見込みで、根拠は弱い。
      焦点距離が ±7% ずれると奥行きが中央値 0.3マスずれるほど敏感なので、信頼度は常に「低」とし、利用者が画面で奥行きを調整する前提にする。
  縦の線の値が見込みと ±15% 以内で合うときだけ、縦の線の値を使う（2つの別の手がかりが合う＝信頼度 中）。
利用者の調整のために、焦点距離だけを変えて H を作り直す h_for_focal(床, f) を用意した（画面では「奥行き」のつまみ1つで済む）。

使い方:
  python align_floor.py --video <動画> --out <床.json> [--check <画像>] [--room-x 6.5 --room-back 4] [--bg <人のいない部屋.png>]
  python align_floor.py --work <曲>        … projects/<曲>/床.json に書き、人のいない部屋を 確認/人のいない部屋.jpg に残し、かかった時間を残す
  python align_floor.py --work <曲> --apply … projects/<曲>/床の調整.json（焦点・部屋・角）で H を作り直し、床.json の「利用者の調整」に入れる
利用者の調整: h_for_focal(床.json の中身, f) で奥行きだけを変える。h_from_corners([((x, y), (u, v)), ...]) で、床の上のマス座標 → 画素 の4点以上から H（画素→マス）を作り直す。
"""
import argparse, glob, json, os, subprocess, sys, tempfile, time
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path.insert(0, str(TOOLS)); sys.path.insert(0, str(HERE))
from common import open  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent)); from project import json_safe  # noqa: E402

DEFAULT_ROOM = {"x": 6.5, "back": 4.0}
PRIOR_HFOV_DEG = 100.0   # 焦点距離の見込み（横の画角）。上の説明を参照
AGREE = 0.15             # 縦の線の値が見込みとこの割合以内なら、縦の線の値を使う
W_LINE = 10.0            # 床の端は強く守る


# ---------------- 1. 人のいない部屋 ----------------
def empty_room(video, step_sec=2.5):
    """間引いたコマ（step_sec 秒おき）の中央値 → RGB の numpy 画像"""
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"fps=1/{step_sec}", "-q:v", "2",
                        os.path.join(d, "f_%04d.jpg")], check=True)
        A = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in sorted(glob.glob(os.path.join(d, "f_*.jpg")))])
    out = np.empty(A.shape[1:], np.uint8)
    for r in range(0, A.shape[1], 64):  # 行ごとに分けて中央値（全部まとめると小数の配列が数GBになる）
        out[r:r + 64] = np.median(A[:, r:r + 64], axis=0).astype(np.uint8)
    return out


def empty_room_range(video, t0, t1, n=15):
    """t0〜t1 秒（カメラが止まっている区間）のコマ n 枚ほどの中央値 → RGB の画像（ズームの端ごとの人のいない部屋。2026-12-09 案 A）"""
    t1 = max(t1, t0 + 0.5); fps = max(n / (t1 - t0), 0.05)
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-to", f"{t1:.3f}", "-i", str(video), "-vf", f"fps={min(fps, 4):.4f}", "-q:v", "2",
                        os.path.join(d, "f_%04d.jpg")], check=True)
        fs = sorted(glob.glob(os.path.join(d, "f_*.jpg")))
        if not fs: raise RuntimeError(f"{t0:.1f}〜{t1:.1f} 秒のコマが読めませんでした")
        A = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in fs])
    out = np.empty(A.shape[1:], np.uint8)
    for r in range(0, A.shape[1], 64):
        out[r:r + 64] = np.median(A[:, r:r + 64], axis=0).astype(np.uint8)
    return out


def empty_room_warped(video, cam, t_end, npz=None, n=60, pad=12):
    """カメラが動く曲の人のいない部屋（2026-12-09 案 A）: 動画全体から n コマを選び、測ったカメラの動き C で t_end のコマの見え方へ
    動かし（M = C(t_end)·C(t)⁻¹）、人の枠（人.npz の box）を隠して、隠れていない画素の中央値を取る。
    止まっている区間のコマだけでは、人がその間ほとんど動かないと人が消えない（sample_song_2 の 0:00〜0:17 は 7 人が並んで立っている）ため。
    どのコマでも隠れた画素は止まっている区間の中央値で埋める"""
    T = np.asarray(cam["t"], float); C = np.array([np.vstack([np.asarray(c, float), [0, 0, 1]]) for c in (cam.get("C_直し") or cam["C"])])
    Cat = lambda t: np.array([np.interp(t, T, C[:, i, j]) for i in range(3) for j in range(3)]).reshape(3, 3)
    Z = np.load(npz, allow_pickle=True) if npz and os.path.exists(npz) else None
    ok = [i for i, h in enumerate(cam.get("測り方") or ["ORB"] * len(T)) if h != "補い"]
    pick = [T[ok[int(k)]] for k in np.linspace(0, len(ok) - 1, n)]
    cap = cv2.VideoCapture(str(video)); W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); Hh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    Ce = Cat(t_end); S = np.zeros((len(pick), Hh, W, 3), np.uint8); V = np.zeros((len(pick), Hh, W), bool)
    for k, t in enumerate(pick):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000); r, fr = cap.read()
        if not r: continue
        m = np.full((Hh, W), 255, np.uint8)
        if Z is not None:
            j = int(np.argmin(np.abs(Z["t"] - t)))
            for b in Z["box"][j][:int(Z["n"][j])]:
                if not np.isfinite(b).all(): continue
                x0, y0, x1, y1 = np.asarray(b).astype(int); m[max(0, y0 - pad):max(0, y1 + pad), max(0, x0 - pad):max(0, x1 + pad)] = 0
        M = (Ce @ np.linalg.inv(Cat(t)))[:2]
        S[k] = cv2.warpAffine(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), M, (W, Hh), flags=cv2.INTER_LINEAR)
        V[k] = cv2.warpAffine(m, M, (W, Hh), flags=cv2.INTER_NEAREST, borderValue=0) > 0
    cap.release()
    out = np.zeros((Hh, W, 3), np.uint8); miss = np.zeros((Hh, W), bool)
    for r in range(0, Hh, 32):  # 行ごとに（メモリのため）
        a = S[:, r:r + 32].astype(np.float32); a[~V[:, r:r + 32]] = np.nan
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning); med = np.nanmedian(a, axis=0)
        miss[r:r + 32] = np.isnan(med[..., 0]); out[r:r + 32] = np.nan_to_num(med).astype(np.uint8)
    return out, miss


def content_rows(I):
    """上下の黒い帯（レターボックス）を除いた行の範囲 [top, bottom)"""
    m = I.mean(axis=(1, 2)); rows = np.where(m > 12)[0]
    return (int(rows[0]), int(rows[-1]) + 1) if len(rows) else (0, I.shape[0])


# ---------------- 2. 床の端の直線 ----------------
def fit(P):
    """外れに強い直線あてはめ: P[:,1] = c0 * P[:,0] + c1。戻り値 (c, 残りのずれの中央値, 使った点の数)"""
    P = np.array(P, float)
    for _ in range(4):
        A = np.c_[P[:, 0], np.ones(len(P))]; c, *_ = np.linalg.lstsq(A, P[:, 1], rcond=None)
        r = P[:, 1] - A @ c; s = np.median(abs(r)) * 1.5 + 0.5; P = P[abs(r) < 3 * s]
    return c, float(np.median(abs(r))), len(P)


def floor_edges(I):
    """床の領域の上の縁から、奥・左・右の床の端を読む。
    戻り値: dict(back=(c, ずれ, 点数) v=c0u+c1, left/right=(c, ずれ, 点数) u=c0v+c1, 点, 床のマスク)"""
    Hh, W = I.shape[:2]; top, bot = content_rows(I)
    br = gaussian_filter(I[..., 0].astype(float) - I[..., 2].astype(float), 2)  # 木の床らしさ
    g = br[top:bot]
    thr, _ = cv2.threshold(np.clip(g, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = np.zeros((Hh, W), bool); mask[top:bot] = g > thr
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)).astype(bool)
    run = 25  # 上から見て、これだけ続けて床なら床の始まり
    pts = []
    for u in range(2, W - 2, 3):
        col = mask[:, u]
        ok = np.where(col[:Hh - run] & (np.lib.stride_tricks.sliding_window_view(col, run).all(axis=1)[:Hh - run]))[0]
        if not len(ok): continue
        v0 = int(ok[0])
        if v0 >= bot - run - 5 or v0 <= top + 2: continue  # 映像の端で切れている所は床の端ではない
        lo, hi = max(v0 - 10, top + 1), min(v0 + 10, bot - 2)
        v = lo + int(np.argmax(np.diff(br[lo:hi + 1, u])))  # 床らしさが一番強く上がる所（細かい位置）
        pts.append((u, v + 0.5))
    pts = np.array(pts)
    # 奥の壁: 一番奥（v が小さい）の帯で、ほぼ真横の線。真ん中寄りの点から始め、合う点を広げる
    vmin = np.percentile(pts[:, 1], 10)
    cand = pts[(pts[:, 1] < vmin + 15) & (abs(pts[:, 0] - W / 2) < W * 0.3)]
    cb, eb, nb = fit(cand)
    rb = pts[:, 1] - (cb[0] * pts[:, 0] + cb[1]); on_b = abs(rb) < max(4.0, 3 * eb)
    ub = pts[on_b, 0]; u_lo, u_hi = np.percentile(ub, 2), np.percentile(ub, 98)
    L = pts[(pts[:, 0] < u_lo - 5) & (rb > 3)]; R = pts[(pts[:, 0] > u_hi + 5) & (rb > 3)]
    cl, el, nl = fit(L[:, ::-1]); cr, er, nr = fit(R[:, ::-1])
    return {"back": (cb, eb, nb), "left": (cl, el, nl), "right": (cr, er, nr), "points": pts, "mask": mask,
            "content_rows": (top, bot)}


# ---------------- 縦の線 ----------------
def vertical_segments(I, edges, min_len=50, max_tilt_deg=25):
    """壁の上（床より上）にある縦に近い線分 [(u1, v1, u2, v2), ...]。暗い部屋でも拾えるよう明るさをならしてから LSD で探す"""
    Hh, W = I.shape[:2]; top, bot = edges["content_rows"]
    gray = cv2.cvtColor(I, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    lsd = cv2.createLineSegmentDetector(0)
    segs = lsd.detect(gray)[0]
    if segs is None: return np.zeros((0, 4))
    segs = segs.reshape(-1, 4)
    du, dv = segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]; ln = np.hypot(du, dv)
    tilt = np.degrees(np.arctan2(abs(du), abs(dv)))
    mid_u, mid_v = (segs[:, 0] + segs[:, 2]) / 2, (segs[:, 1] + segs[:, 3]) / 2
    # 床より上だけ（床の模様の縦の短い線を除く）。床の上の縁は奥の線・左右の線のうち一番上
    cb, cl, cr = edges["back"][0], edges["left"][0], edges["right"][0]
    v_floor = cb[0] * mid_u + cb[1]
    vl = (mid_u - cl[1]) / cl[0]; vr = (mid_u - cr[1]) / cr[0]  # 左右の壁の床の端の、その列での v
    v_floor = np.maximum(v_floor, np.where(mid_u < W / 2, vl, vr))
    keep = (ln >= min_len) & (tilt <= max_tilt_deg) & (segs[:, [1, 3]].max(1) < v_floor + 3) & (segs[:, [1, 3]].min(1) > top + 3) \
        & (segs[:, [0, 2]].min(1) > 3) & (segs[:, [0, 2]].max(1) < W - 3)
    return segs[keep]


# ---------------- 3. カメラ ----------------
def rot(p):
    """世界の向き → カメラの向き（x 右、y 前、z 上）。p は project と同じ並び"""
    lf, pit, yaw, rol = p[:4]
    cyw, syw = np.cos(yaw), np.sin(yaw); cp, sp = np.cos(pit), np.sin(pit); cr_, sr = np.cos(rol), np.sin(rol)
    Rz = np.array([[cyw, -syw, 0], [syw, cyw, 0], [0, 0, 1]])
    Rp = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])  # pit だけ下を向く（前の向き (0, cos, −sin)）
    Rr = np.array([[cr_, 0, -sr], [0, 1, 0], [sr, 0, cr_]])
    return Rr @ Rp @ Rz


def project(p, X, Y, Z=0.0, size=(1920, 1080)):
    """床のマス (X, Y)（高さ Z）→ 映像の画素。p = [log f, 下向き, 左右の向き, 傾き, カメラの横 x, 高さ, カメラの奥行き y]
    （床に合わせたHを作る.py の project と同じ式。高さ Z を足した）"""
    lf, pit, yaw, rol, cx, h, cy = p; f = np.exp(lf); CX, CY = size[0] / 2, size[1] / 2
    X = np.asarray(X, float); Pw = np.stack([X - cx, np.asarray(Y, float) - cy + 0 * X, Z - h + 0 * X], -1)
    q = Pw @ rot(p).T
    return np.stack([CX + f * q[..., 0] / q[..., 1], CY - f * q[..., 2] / q[..., 1]], -1)


def line_res(P, c, swap):
    """点が直線からどれだけ外れているか（画素）"""
    u, v = P[..., 0], P[..., 1]
    return (u - (c[0] * v + c[1])) / np.hypot(1, c[0]) if swap else (v - (c[0] * u + c[1])) / np.hypot(1, c[0])


def vp_from_segments(segs, iters=4, tol_deg=1.0):
    """線分の集まりが向かう1点（消失点、同次座標）。長さで重みをつけ、合わない線分を除いて解き直す。戻り値 (点 or None, 使った線分)"""
    S = np.asarray(segs, float)
    for _ in range(iters):
        if len(S) < 3: return None, S
        p1 = np.c_[S[:, :2], np.ones(len(S))]; p2 = np.c_[S[:, 2:], np.ones(len(S))]
        L = np.cross(p1, p2); L /= np.linalg.norm(L[:, :2], axis=1, keepdims=True)
        w = np.hypot(*(S[:, 2:] - S[:, :2]).T)
        vp = np.linalg.svd(L * w[:, None])[2][-1]
        # 線分の向きと「中点→消失点」の向きの角度
        m = (S[:, :2] + S[:, 2:]) / 2; d = vp[:2] - m * vp[2]; t = S[:, 2:] - S[:, :2]
        ang = np.degrees(np.arccos(np.clip(abs(np.sum(d * t, 1)) / (np.linalg.norm(d, axis=1) * np.linalg.norm(t, axis=1) + 1e-12), 0, 1)))
        keep = ang < tol_deg
        if keep.all(): break
        S = S[keep]
    return vp, S


def focal_from_vps(vp_floor, vp_vert, size):
    """直交する2つの消失点から焦点距離（光軸は映像の中心と仮定）。vp_vert は同次座標。決まらなければ None"""
    c = np.array([size[0] / 2, size[1] / 2])
    if vp_vert is None or abs(vp_vert[2]) < 1e-12: return None
    v3 = vp_vert[:2] / vp_vert[2]; f2 = -np.dot(np.asarray(vp_floor) - c, v3 - c)
    return float(np.sqrt(f2)) if f2 > 0 else None


def solve_camera(edges, room, size, f):
    """床の端3本と焦点距離 f からカメラを求める（壁だけでは f が決まらないので f は与える）"""
    cb, cl, cr = edges["back"][0], edges["left"][0], edges["right"][0]
    W, Hh = size; CY = Hh / 2
    vp_v = (cl[1] - cr[1]) / (cr[0] - cl[0])
    Zs = np.linspace(-5, room["back"], 12); Xs = np.linspace(-room["x"], room["x"], 12)

    def full(q):  # 傾き（roll）は 0（奥の床の端が映像で真横）
        return [np.log(f), q[0], q[1], 0.0, q[2], q[3], q[4]]

    def resid(q):
        p = full(q)
        L = project(p, np.full_like(Zs, -room["x"]), Zs, size=size); R = project(p, np.full_like(Zs, room["x"]), Zs, size=size)
        B = project(p, Xs, np.full_like(Xs, room["back"]), size=size)
        r = [W_LINE * line_res(L, cl, True), W_LINE * line_res(R, cr, True), W_LINE * line_res(B, cb, False)]
        return np.concatenate(r)

    best = least_squares(resid, [np.arctan((CY - vp_v) / f), 0.0, 0.0, 3.0, -12.0], loss="soft_l1", f_scale=3.0)
    p = full(best.x)
    nl = 36; rl = resid(best.x)[:nl] / W_LINE
    return p, {"床の端との合い方_px": {"中央値": float(np.median(abs(rl))), "最大": float(abs(rl).max())}}


def H_from_camera(p, size):
    """カメラ → H（映像の画素 → マス）"""
    gx, gy = np.meshgrid(np.linspace(-8, 8, 9), np.linspace(-5, 5, 6)); g = np.c_[gx.ravel(), gy.ravel()]
    px = project(p, g[:, 0], g[:, 1], size=size)
    Hn, _ = cv2.findHomography(px.astype(np.float64), g.astype(np.float64), 0)
    return Hn / Hn[2, 2]


def edges_of(D):
    """床.json の中身 → floor_edges と同じ形（線だけ）"""
    e = D["floor_edges_px"]; z = (0.0, 0)
    return {"back": (np.array(e["back_v_of_u"]), *z), "left": (np.array(e["left_u_of_v"]), *z), "right": (np.array(e["right_u_of_v"]), *z)}


def edges_from_points(P):
    """2026-12-09 使用者「手前の丸は角ではなく、床の端が画面の端に来る所」: 端の線で合わせる。
    P = [奥の左の角, 奥の右の角, 左の床の端の線の上の点, 右の床の端の線の上の点]（画素）→ floor_edges_px の線（奥 v(u)、左右 u(v)）"""
    (u0, v0), (u1, v1), (u2, v2), (u3, v3) = [tuple(map(float, q)) for q in P]
    if abs(u1 - u0) < 1 or abs(v2 - v0) < 1 or abs(v3 - v1) < 1: raise ValueError("端の線の点が近すぎます（奥の 2 つの角は左右に、端の線の点は奥の角より手前に置いてください）")
    b = (v1 - v0) / (u1 - u0); l = (u2 - u0) / (v2 - v0); r = (u3 - u1) / (v3 - v1)
    return {"back_v_of_u": [b, v0 - b * u0], "left_u_of_v": [l, u0 - l * v0], "right_u_of_v": [r, u1 - r * v1]}


def h_from_lines(D, P, f):
    """端の線（edges_from_points）と焦点距離 f から H（画素 → マス）とカメラ。D は部屋と映像の大きさだけ使う"""
    E = edges_from_points(P); rx, rb = D["部屋"]["左右の壁_x"], D["部屋"]["奥の壁_y"]; size = tuple(D["部屋"]["映像の大きさ"])
    P = np.asarray(P, float); lf = np.log(float(f)); Ys = np.linspace(-6, rb, 15)
    cl, cr = E["left_u_of_v"], E["right_u_of_v"]

    def resid(q):  # 傾き（roll）も解く。奥の 2 角は点で、左右の床の端は線で合わせる
        p = [lf, *q]
        C = project(p, [-rx, rx], [rb, rb], size=size)
        L = project(p, np.full_like(Ys, -rx), Ys, size=size); R = project(p, np.full_like(Ys, rx), Ys, size=size)
        return np.concatenate([(C - P[:2]).ravel(), 0.3 * line_res(L, cl, True), 0.3 * line_res(R, cr, True)])

    CY = size[1] / 2; best = None
    for pit in (0.05, 0.15, 0.3):  # 下向きの角度の初めの値を変えて、いちばん合うもの
        try:
            r = least_squares(resid, [pit, 0.0, 0.0, 0.0, 3.0, -12.0], loss="soft_l1", f_scale=3.0)
        except Exception:
            continue
        if best is None or r.cost < best.cost: best = r
    p = [lf, *best.x]
    C = project(p, [-rx, rx], [rb, rb], size=size)
    fit = {"床の端との合い方_px": {"角の最大": float(np.abs(C - P[:2]).max()), "最大": float(np.abs(best.fun).max())}}
    return H_from_camera(p, size).tolist(), camera_dict(p, size), E, fit


def h_for_focal(D, f):
    """利用者の調整（奥行き）: 床.json の中身 D の床の端はそのまま、焦点距離 f（px）だけ変えて H（画素→マス、list）とカメラを作り直す"""
    if D.get("端の線の点"):  # 端の線で合わせた後は、奥行きのつまみも同じ解き方（奥の 2 角と左右の端の線を守る）
        Hn, cam, _, _ = h_from_lines(D, D["端の線の点"], f); return Hn, cam
    room = {"x": D["部屋"]["左右の壁_x"], "back": D["部屋"]["奥の壁_y"]}; size = tuple(D["部屋"]["映像の大きさ"])
    p, _ = solve_camera(edges_of(D), room, size, float(f))
    return H_from_camera(p, size).tolist(), camera_dict(p, size)


def camera_dict(p, size):
    return {"f": float(np.exp(p[0])), "pitch_deg": float(np.degrees(p[1])), "yaw_deg": float(np.degrees(p[2])),
            "roll_deg": float(np.degrees(p[3])), "x": float(p[4]), "y": float(p[6]), "height": float(p[5]),
            "cx": size[0] / 2, "cy": size[1] / 2, "横の画角_deg": float(np.degrees(2 * np.arctan(size[0] / 2 / np.exp(p[0]))))}


def h_from_corners(pairs):
    """利用者の調整: [((マスx, マスy), (画素u, 画素v)), ...]（4点以上、ふつうはグリッドの4つの角）→ H（画素→マス、3x3 の list）"""
    P = np.array([[*m, *px] for m, px in pairs], float)
    if len(P) < 4: raise ValueError("4点以上が必要です")
    Hn, _ = cv2.findHomography(P[:, 2:4], P[:, 0:2], 0)
    if Hn is None: raise ValueError("H を作れませんでした（点が一直線に並んでいないか確かめてください）")
    return (Hn / Hn[2, 2]).tolist()


def to_px(Hm, X, Y):
    """マス → 画素（H は画素→マス）"""
    Hi = np.linalg.inv(np.asarray(Hm)); P = np.stack([X, Y, np.ones_like(X)], -1) @ Hi.T
    return P[..., :2] / P[..., 2:]


def to_cell(Hm, U, V):
    P = np.stack([U, V, np.ones_like(U)], -1) @ np.asarray(Hm).T
    return P[..., :2] / P[..., 2:]


# ---------------- まとめ ----------------
def auto_floor(I, room=None):
    """人のいない部屋の画像 I（RGB）→ 床.json の中身（dict）"""
    room = {**DEFAULT_ROOM, **(room or {})}
    Hh, W = I.shape[:2]; size = (W, Hh)
    E = floor_edges(I)
    cb, cl, cr = E["back"][0], E["left"][0], E["right"][0]
    vp_v = (cl[1] - cr[1]) / (cr[0] - cl[0]); vp_u = cl[0] * vp_v + cl[1]
    f_prior = (W / 2) / np.tan(np.radians(PRIOR_HFOV_DEG / 2))
    segs = vertical_segments(I, E)
    vp3, segs = vp_from_segments(segs) if len(segs) >= 3 else (None, segs)
    f_vert = focal_from_vps((vp_u, vp_v), vp3, size) if len(segs) >= 3 else None
    if f_vert and abs(f_vert / f_prior - 1) < AGREE:
        f, conf = f_vert, "中"
        reason = f"縦の線 {len(segs)} 本から出した値（{f_vert:.0f}px）が広角の見込み（横 {PRIOR_HFOV_DEG:.0f}°、{f_prior:.0f}px）と ±{AGREE * 100:.0f}% 以内で合ったので、縦の線の値を使った"
    else:
        f, conf = f_prior, "低"
        why = (f"縦の線 {len(segs)} 本から出した値は {f_vert:.0f}px で、見込みと合わない（映像の切り抜きで光軸が中心にないと縦の線の値は狂う）" if f_vert
               else f"縦の線から値を出せなかった（{len(segs)} 本）")
        reason = f"床の端だけでは焦点距離が決まらないので、練習動画に多い広角の見込み（横 {PRIOR_HFOV_DEG:.0f}°）にした。{why}。画面で奥行きを確かめて調整すること"
    p, fitinfo = solve_camera(E, room, size, f)
    f_info = {"見込み_f": float(f_prior), "縦の線_f": f_vert, "縦の線の数": int(len(segs)),
              "縦の消失点": [float(vp3[0] / vp3[2]), float(vp3[1] / vp3[2])] if vp3 is not None and abs(vp3[2]) > 1e-12 else None}
    Hn = H_from_camera(p, size)
    line_conf = "高" if max(E[k][1] for k in ("back", "left", "right")) < 2.5 else "中" if max(E[k][1] for k in ("back", "left", "right")) < 6 else "低"
    return {
        "note": f"床のマスを映像から自動で合わせた（{Path(__file__).name}）。左右の壁 x=±{room['x']}、奥の壁 y=+{room['back']}、マスは床の上で正方形。"
                "H は映像の画素 → マス（映像と図の対応.json と同じ向き）",
        "H": Hn.tolist(),
        "camera": camera_dict(p, size),
        "floor_edges_px": {"back_v_of_u": list(map(float, cb)), "left_u_of_v": list(map(float, cl)), "right_u_of_v": list(map(float, cr)),
                           "vanishing": [float(vp_u), float(vp_v)]},
        "部屋": {"左右の壁_x": room["x"], "奥の壁_y": room["back"], "映像の大きさ": [W, Hh], "映像のある行": list(E["content_rows"])},
        "隠れの上限": {"value": 1.0, "note": "足が前の人に隠れている枠は、前の人の位置からこのマス数より奥には置かない（映像と図の対応.json と同じ既定）"},
        "自動": {
            "床の端": {k: {"ずれの中央値_px": round(E[k][1], 2), "点の数": int(E[k][2])} for k in ("back", "left", "right")},
            "床の端の信頼度": line_conf,
            "焦点距離": {**f_info, "選んだ": float(np.exp(p[0])), "理由": reason, "信頼度": conf},
            **fitinfo,
            "縦の線_px": [list(map(float, q)) for q in segs],
        },
        "利用者の調整": {},
    }


def draw_grid(d, Hm, size, color, top_bot, step=1.0, sub=None, room=None, width=2):
    """H のグリッドを描く（x −8.5〜8.5、y −6〜6）。sub を与えると細い補助線"""
    W, Hh = size; top, bot = top_bot
    def seg_line(P, col, w):
        ok = np.isfinite(P).all(1) & (P[:, 1] > top - 50)
        pts = [tuple(map(float, q)) for q in P[ok]]
        if len(pts) > 1: d.line(pts, fill=col, width=w)
    t = np.linspace(-8.5, 8.5, 200); s = np.linspace(-6, 6, 200)
    if sub:
        for x in np.arange(-8.5, 8.51, sub):
            if abs(x / step - round(x / step)) > 1e-6: seg_line(to_px(Hm, np.full_like(s, x), s), sub_color(color), 1)
        for y in np.arange(-6, 6.01, sub):
            if abs(y / step - round(y / step)) > 1e-6: seg_line(to_px(Hm, t, np.full_like(t, y)), sub_color(color), 1)
    for x in np.arange(-8, 8.01, step): seg_line(to_px(Hm, np.full_like(s, x), s), color, width)
    for y in np.arange(-6, 6.01, step): seg_line(to_px(Hm, t, np.full_like(t, y)), color, width)
    if room:  # 部屋の床の端
        R = [(-room["x"], -6), (-room["x"], room["back"]), (room["x"], room["back"]), (room["x"], -6)]
        P = np.concatenate([to_px(Hm, np.linspace(a[0], b[0], 50), np.linspace(a[1], b[1], 50)) for a, b in zip(R, R[1:])])
        seg_line(P, color, width + 2)


def sub_color(c):
    return {"yellow": (150, 150, 0), "cyan": (0, 130, 150), "magenta": (150, 0, 150)}.get(c, c)


def compare(H_auto, H_ref, room):
    """床のマス（x −部屋x〜部屋x、y −6〜奥、0.5マスおき）を H_ref で画素に戻し、H_auto でマスに直したずれ（マス）"""
    gx, gy = np.meshgrid(np.arange(-room["x"], room["x"] + 1e-6, 0.5), np.arange(-6, room["back"] + 1e-6, 0.5))
    X, Y = gx.ravel(), gy.ravel(); P = to_px(H_ref, X, Y); Q = to_cell(H_auto, P[:, 0], P[:, 1])
    e = np.hypot(Q[:, 0] - X, Q[:, 1] - Y)
    return e, P


# ---------------- 利用者の調整（画面 floor.html） ----------------
FOCAL_TABLE = list(range(400, 2001, 25))  # 画面の「奥行き」つまみ用に、焦点距離ごとの H を先に作っておく


def focal_table(D):
    """床.json の床の端と部屋から、焦点距離 f ごとの H（9要素、H[2][2]=1）。画面(JS)がつまみを動かすたびに、近い2つの間を補間して使う"""
    out = []
    for f in FOCAL_TABLE:
        try:
            Hn, _ = h_for_focal(D, f)
        except Exception:
            continue
        out.append({"f": f, "H": np.asarray(Hn).ravel().tolist()})
    return out


def apply_adjust(D, adj):
    """利用者の調整 adj（床の調整.json の中身）を、自動の床.json の中身 D に当てて返す（D を書き換える）。
    角が4点以上あれば角で、無ければ焦点（と部屋）で H を作り直す。自動の H は D["自動"]["H"] に残し、何度当て直しても自動から作る"""
    A = D.setdefault("自動", {})
    A.setdefault("H", [list(r) for r in D["H"]]); A.setdefault("camera", dict(D["camera"]))
    if "部屋_自動" not in A: A["部屋_自動"] = dict(D["部屋"])
    D["H"] = [list(r) for r in A["H"]]; D["camera"] = dict(A["camera"]); D["部屋"] = dict(A["部屋_自動"])
    room = adj.get("部屋") or {}
    if "左右の壁_x" in room: D["部屋"]["左右の壁_x"] = float(room["左右の壁_x"])
    if "奥の壁_y" in room: D["部屋"]["奥の壁_y"] = float(room["奥の壁_y"])
    used = {}
    corners = adj.get("角") or []
    lines = adj.get("線") or []
    if len(lines) == 4:  # 端の線で合わせる: 奥の 2 角＋左右の床の端の線、奥行きは焦点距離（つまみ）
        A.setdefault("floor_edges_px", dict(D["floor_edges_px"]))
        f = float(adj.get("焦点") or D["camera"]["f"])
        D["H"], D["camera"], E, fit = h_from_lines(D, lines, f)
        D["floor_edges_px"] = {**D["floor_edges_px"], **E}; D["端の線の点"] = [list(map(float, q)) for q in lines]
        used = {"方法": "線", "線": lines, "焦点": f, "端の線との合い方_px": fit.get("床の端との合い方_px")}
    elif len(corners) >= 4:
        D.pop("端の線の点", None)
        D["H"] = h_from_corners([((c[0][0], c[0][1]), (c[1][0], c[1][1])) for c in corners])
        used = {"方法": "角", "角": corners}
    elif adj.get("焦点"):
        D["H"], D["camera"] = h_for_focal(D, float(adj["焦点"]))
        used = {"方法": "奥行き", "焦点": float(adj["焦点"])}
    elif room:
        D["H"], D["camera"] = h_for_focal(D, A["camera"]["f"]); used = {"方法": "部屋"}
    else:
        raise ValueError("床の調整.json に 焦点 か 角（4点以上）か 部屋 が必要です")
    if room: used["部屋"] = {k: D["部屋"][k] for k in ("左右の壁_x", "奥の壁_y")}
    rm = {"x": D["部屋"]["左右の壁_x"], "back": D["部屋"]["奥の壁_y"]}
    e, _ = compare(np.array(D["H"]), np.array(A["H"]), rm)
    used["自動との違い_マス"] = {"中央値": round(float(np.median(e)), 3), "最大": round(float(e.max()), 3)}
    D["利用者の調整"] = {**used, "日時": time.strftime("%Y-%m-%d %H:%M:%S")}
    return D


def floor_failed(D):
    """自動合わせが失敗していれば理由（文字列）、合っていれば None（2026-12-09 sample_song_2: 右の壁の線が 0 点で pitch 629°、グリッドが画面の外）"""
    W, Hh = D["部屋"]["映像の大きさ"]; A = D["自動"]
    few = [k for k, v in A["床の端"].items() if not v["点の数"] or v["点の数"] < 5]
    if few: return f"床の端の線が見つからない（{'・'.join({'back': '奥', 'left': '左', 'right': '右'}[k] for k in few)}）"
    pitch = (D.get("camera") or {}).get("pitch_deg")
    if pitch is None or not (0 < pitch < 90): return f"カメラの見込みがありえない値（下向き {pitch}°）"
    try:
        Hi = np.linalg.inv(np.array(D["H"], float)); R = D["部屋"]
        for x, y in ((-R["左右の壁_x"], R["奥の壁_y"]), (R["左右の壁_x"], R["奥の壁_y"]), (R["左右の壁_x"], 0.0), (-R["左右の壁_x"], 0.0)):
            u, v, s = Hi @ np.array([x, y, 1.0])
            if not np.isfinite([u, v, s]).all() or s <= 0 or not (-0.5 * W < u / s < 1.5 * W and -0.5 * Hh < v / s < 1.5 * Hh):
                return "グリッドが画面に収まらない"
    except np.linalg.LinAlgError:
        return "H が作れない"
    return None


def fallback_floor(D, why):
    """自動合わせの失敗: 画面の下半分に収まる台形で H を置き、角で合わせるから始めてもらう（焦点の表は空にする）"""
    import cv2
    W, Hh = D["部屋"]["映像の大きさ"]; R = D["部屋"]; x, back = R["左右の壁_x"], R["奥の壁_y"]
    px = np.float32([[0.30 * W, 0.58 * Hh], [0.70 * W, 0.58 * Hh], [0.92 * W, 0.86 * Hh], [0.08 * W, 0.86 * Hh]])
    cell = np.float32([[-x, back], [x, back], [x, 0.0], [-x, 0.0]])
    D["H"] = cv2.getPerspectiveTransform(px, cell).tolist()
    D["自動"]["失敗"] = why
    D["自動"]["失敗のときの直し方"] = "床の画面の「角で合わせる」で、黄色い丸 4 つ（奥の左右の角・手前の左右の壁際）を本当の床の位置へ動かしてください"
    D["note"] = f"自動では床を合わせられなかった（{why}）。画面の下半分に仮の台形を置いた。角で合わせること"
    return D


def archive_json(work, name):
    """前の版を 履歴/ に残す"""
    p = work.path(name)
    if p.exists():
        h = work.path("履歴"); h.mkdir(exist_ok=True)
        (h / f"{p.stem}_{time.strftime('%Y%m%d-%H%M%S')}{p.suffix}").write_bytes(p.read_bytes())


def stopped_span(cam, t, tol=0.005, cap=20.0):
    """時刻 t を含み、拡大率が t の値から tol（0.5%）以内で続く区間 [t0, t1]（cap 秒まで。人のいない部屋はここのコマだけで作る）"""
    T = np.asarray(cam["t"], float); L = np.log(np.asarray(cam["拡大率"], float)); k = int(np.argmin(np.abs(T - t)))
    a = b = k
    while a > 0 and abs(L[a - 1] - L[k]) < tol and T[k] - T[a - 1] <= cap: a -= 1
    while b < len(T) - 1 and abs(L[b + 1] - L[k]) < tol and T[b + 1] - T[k] <= cap: b += 1
    t0, t1 = float(T[a]), float(T[b])
    if t1 - t0 < 1.0: t0, t1 = max(0.0, t - 0.5), t + 0.5
    return [round(t0, 2), round(t1, 2)]


def camera_of(w, a=None):
    """カメラ.json（無ければ測る）。動いていなければ None"""
    p = w.path("カメラ.json")
    if not p.exists():
        import camera_motion
        print("カメラ.json が無いので、先にカメラの動きを測ります")
        camera_motion.run(w, job="床を合わせる")
    cam = json.load(open(p))
    return cam if cam.get("動いているか") else None


def work_ends(w, cam, room):
    """カメラが動く曲: ズームの端 2 つ（使用者の答え ズームの端の答え.json、無ければ カメラ.json の候補）のそれぞれで、
    止まっている区間のコマだけから人のいない部屋を作る。床は寄った端の部屋で自動で合わせ（失敗なら仮の台形）、床.json の 時刻 を寄った端にする。
    引いた端の床は、画面が C(t) で計算した物から始めて使用者が角で合わせる（床.json の カメラの基準 に入る）"""
    import floor_map
    ans = {}
    if w.path("ズームの端の答え.json").exists():
        try: ans = json.load(open(w.path("ズームの端の答え.json")))
        except ValueError: ans = {}
    cand = cam.get("ズームの端の候補") or {}
    ends = {}
    for k in ("寄", "引"):
        t = ans.get(k, (cand.get(k) or {}).get("t"))
        if t is None: raise ValueError(f"ズームの端（{k}）が決まりません")
        ends[k] = {"t": round(float(t), 2), "区間": stopped_span(cam, float(t)), "選んだ": "使用者" if k in ans else "自動の候補"}
        i = int(np.argmin(np.abs(np.asarray(cam["t"]) - float(t)))); ends[k]["拡大率"] = cam["拡大率"][i]
    imgs = {}
    for n_, k in enumerate(("寄", "引")):
        a0, a1 = ends[k]["区間"]
        w.progress("床を合わせる", 10 + 30 * n_, f"{'寄った' if k == '寄' else '引いた'}端（{a0:.1f}〜{a1:.1f} 秒）の人のいない部屋を作っています")
        I = empty_room_range(w.video(), a0, a1)  # 止まっている区間だけ（人が動かないと残る）
        Iw, miss = empty_room_warped(w.video(), cam, ends[k]["t"], w.path("人.npz"))  # 全体のコマをカメラの動きで合わせて人を消す
        I = np.where(miss[..., None], I, Iw); ends[k]["人のいない部屋の作り方"] = f"動画全体の 60 コマをカメラの動きでこの端の見え方に合わせ、人の枠を隠した中央値（どのコマでも隠れた {miss.mean():.1%} の画素は {a0:.1f}〜{a1:.1f} 秒の中央値）"
        rel = f"確認/人のいない部屋_{k}.jpg"
        Image.fromarray(I).save(w.path(rel), quality=92); ends[k]["人のいない部屋"] = rel; imgs[k] = I
    w.progress("床を合わせる", 70, "寄った端の部屋で床の端とカメラを求めています")
    D = auto_floor(imgs["寄"], room); D["自動"]["動画"] = str(w.video()); D["自動"]["人のいない部屋"] = ends["寄"]["人のいない部屋"]
    why = floor_failed(D)
    if why: D = fallback_floor(D, why); D["焦点の表"] = []; print("自動の床合わせに失敗:", why, "→ 仮の台形を置いた")
    else: D["焦点の表"] = focal_table(D)
    D["時刻"] = ends["寄"]["t"]; D["ズームの端"] = ends; D["カメラの基準"] = []
    D["ズームの端の説明"] = ("カメラが動く（カメラ.json）。床.json の H と 時刻 は寄った端のコマの床。ほかの時刻は floor_map.py が C(t) で動かす。"
                        "カメラの基準 は使用者が合わせた端・確かめのコマの H（2 つ以上あると食い違いを出し、0.25 マスより大きければ C を直す）")
    return D


def work_main(a):
    from project import Work
    w = Work(a.work)
    if a.sync_checks: sync_checks(w); return w.progress("床を合わせる", 100, "床の確かめの答えを 正解データ/床の確かめ.json に写しました", done=True)
    if a.apply: return work_apply(w, a)
    room = {"x": a.room_x, "back": a.room_back}
    cam = camera_of(w)
    if cam is not None:
        try:
            with w.timer("4 床", 装置="CPU", 内容="ズームの端") as tm:
                D = work_ends(w, cam, room)
                archive_json(w, "床.json")
                json.dump(json_safe(D), open(w.path("床.json"), "w"), ensure_ascii=False, indent=1, allow_nan=False)
                import floor_map; floor_map.bake(w.dir)
                if not w.path("床の確かめの答え.json").exists():  # 画面が読む（無いと 404 になるので空で置く）
                    json.dump({"答え": []}, open(w.path("床の確かめの答え.json"), "w"), ensure_ascii=False)
                tm["ズームの端"] = {k: v["t"] for k, v in D["ズームの端"].items()}
            e = D["ズームの端"]
            w.progress("床を合わせる", 100, f"カメラが動くので、ズームの端（寄った端 {e['寄']['t']:.1f} 秒・引いた端 {e['引']['t']:.1f} 秒）で部屋の写真を作りました。"
                       + ("自動では床を合わせられませんでした（" + D["自動"]["失敗"] + "）。" if D["自動"].get("失敗") else "")
                       + "床の画面で、それぞれの端の床を合わせてください", done=True)
        except Exception as ex:
            w.progress("床を合わせる", 0, "失敗", error=str(ex)); raise
        return
    bgp = w.path("確認") / "人のいない部屋.jpg"; bgp.parent.mkdir(exist_ok=True)
    w.progress("床を合わせる", 0, "人のいない部屋を作っています")
    try:
        with w.timer("4 床", 装置="CPU") as tm:
            print("人のいない部屋を作っています（CPU の ffmpeg）:", w.video())
            I = empty_room(w.video()); Image.fromarray(I).save(bgp, quality=92)
            w.progress("床を合わせる", 50, "床の端とカメラを求めています")
            D = auto_floor(I, room); D["自動"]["動画"] = str(w.video()); D["自動"]["人のいない部屋"] = "確認/人のいない部屋.jpg"
            w.progress("床を合わせる", 80, "つまみ用の表を作っています")
            why = floor_failed(D)
            if why: D = fallback_floor(D, why); D["焦点の表"] = []; print("自動の床合わせに失敗:", why, "→ 仮の台形を置いた")
            else: D["焦点の表"] = focal_table(D)
            archive_json(w, "床.json")
            json.dump(json_safe(D), open(w.path("床.json"), "w"), ensure_ascii=False, indent=1, allow_nan=False)
            tm["焦点距離"] = round(D["camera"]["f"], 1)
        c = D["camera"]
        print(f"床.json を書きました。焦点 {c['f']:.0f}px 横の画角 {c['横の画角_deg']:.0f}° 信頼度 {D['自動']['焦点距離']['信頼度']}")
        w.progress("床を合わせる", 100, ("自動では床を合わせられませんでした（" + D["自動"]["失敗"] + "）。床の画面の「角で合わせる」で黄色い丸 4 つを床の角へ動かしてください")
                   if D["自動"].get("失敗") else "床のマスを自動で置きました。画面で合わせてください", done=True)
    except Exception as ex:
        w.progress("床を合わせる", 0, "失敗", error=str(ex)); raise


def sync_checks(w):
    """画面の 床の確かめの答え.json（ランダムな一例の 良い／ずれている）を 正解データ/床の確かめ.json に写す（評価に使う）"""
    p = w.path("床の確かめの答え.json")
    if not p.exists(): return
    q = w.path("正解データ"); q.mkdir(exist_ok=True)
    D = json.load(open(p))
    D = {"説明": "床の確かめ（floor.html のランダムな一例）。答え=良い/ずれている、t=時刻、基準=その時の床の基準。ずれているの後に合わせた H は 床.json の カメラの基準（元=確かめ）",
         "曲": w.song, "答え": D.get("答え", D) if isinstance(D, dict) else D}
    json.dump(json_safe(D), open(q / "床の確かめ.json", "w"), ensure_ascii=False, indent=1, allow_nan=False)


def upsert_anchor(D, src, t, Hm, how):
    """床.json の カメラの基準 に使用者が合わせた H を入れる（同じ元・同じ時刻（0.05 秒以内）は置き換え。寄・引は 1 つずつ）"""
    L = [x for x in (D.get("カメラの基準") or []) if not (x.get("元") == src and (src in ("寄", "引") or abs(float(x["t"]) - t) < 0.05))]
    L.append({"元": src, "t": round(float(t), 3), "H": [list(map(float, r)) for r in np.asarray(Hm, float)], **how, "日時": time.strftime("%Y-%m-%d %H:%M:%S")})
    D["カメラの基準"] = sorted(L, key=lambda x: x["t"])


def work_apply(w, a):
    from progress_log import record
    adj = json.load(open(w.path("床の調整.json")))
    D = json.load(open(w.path("床.json")))
    target = adj.get("対象") or "寄"
    w.progress("床を合わせる", 10, "床の調整を当てています")
    try:
        with w.timer("4 床", 装置="CPU", 内容="調整を当てる" if target == "寄" else f"調整を当てる（{target}）") as tm:
            if target == "寄":
                apply_adjust(D, adj)
                D["焦点の表"] = focal_table(D) if D["利用者の調整"].get("方法") == "線" else (D.get("焦点の表") or focal_table(D))  # 端の線を変えたら奥行きのつまみの表も作り直す
                if D.get("ズームの端"): upsert_anchor(D, "寄", float(D["時刻"]), D["H"], {"方法": D["利用者の調整"]["方法"]})
            else:  # 引いた端・確かめのコマ（2026-12-09 案 A）: 角 4 つか端の線で、そのコマの H を作る
                corners = adj.get("角") or []; lines = adj.get("線") or []
                t = float(adj.get("時刻") if adj.get("時刻") is not None else D["ズームの端"]["引"]["t"])
                if len(lines) == 4:
                    # 焦点距離は、寄った端で合わせた値をカメラの拡大率の比で変える（ズームは焦点距離の変化）
                    cam = json.load(open(w.path("カメラ.json"))); T = np.asarray(cam["t"], float); S = np.asarray(cam["拡大率"], float)
                    t0 = float(D.get("時刻") or D["ズームの端"]["寄"]["t"]); f0 = float(adj.get("焦点") or D["camera"]["f"])
                    f = f0 * float(np.interp(t, T, S)) / float(np.interp(t0, T, S))
                    Hn, _, _, fit = h_from_lines(D, lines, f)
                    upsert_anchor(D, target, t, Hn, {"方法": "線", "線": lines, "焦点": round(f, 1), "端の線との合い方_px": fit.get("床の端との合い方_px")})
                elif len(corners) >= 4:
                    upsert_anchor(D, target, t, h_from_corners([((c[0][0], c[0][1]), (c[1][0], c[1][1])) for c in corners]), {"方法": "角", "角": corners})
                else: raise ValueError("引いた端・確かめのコマは、角（4 点）か端の線（4 点）で合わせてください")
            archive_json(w, "床.json")
            json.dump(json_safe(D), open(w.path("床.json"), "w"), ensure_ascii=False, indent=1, allow_nan=False)
            rep = None
            if D.get("ズームの端"):
                import floor_map
                rep = floor_map.bake(w.dir); D = json.load(open(w.path("床.json"))); tm["ズームの確かめ"] = {k: (rep or {}).get(k) for k in ("基準の数", "四隅の最大_前", "直した", "四隅の最大_後")}
            sync_checks(w)
        if target != "寄":
            msg = f"{'引いた端' if target == '引' else '確かめのコマ'}（{t:.2f} 秒）の床を基準に入れました"
            if rep and rep.get("食い違い_前"):
                msg += f"。計算との食い違い 四隅で最大 {rep['四隅の最大_前']:.2f} マス" + (f" → 直した後 {rep['四隅の最大_後']:.2f} マス" if rep.get("直した") else f"（直すと {rep['直さなかった']['直した後の最大']:.2f} マスに悪くなるので直さない）" if rep.get("直さなかった") else "（0.25 マス以下なので直さない）")
            record(w, "4 床", "床のマスの調整", 分類="利用者の直し", 画像=False, 利用者={"対象": target, "時刻": t, "方法": "線" if adj.get("線") else "角"},
                   値={k: (rep or {}).get(k) for k in ("四隅の最大_前", "直した", "四隅の最大_後")}, メモ=msg)
            print(msg); w.progress("床を合わせる", 100, msg, done=True); return
        u = D["利用者の調整"]
        record(w, "4 床", "床のマスの調整", 分類="利用者の直し", 画像=False,
               AI={"方法": "自動", "焦点": round(D["自動"]["camera"]["f"], 1)}, 利用者=u,
               値=u["自動との違い_マス"], メモ=f"{u['方法']}で調整。自動との違い 中央値 {u['自動との違い_マス']['中央値']} マス、最大 {u['自動との違い_マス']['最大']} マス")
        w.stage_done("4 床", 調整=u["方法"], 自動との違い_中央値=u["自動との違い_マス"]["中央値"])
        print("床.json に利用者の調整を入れました:", u)
        zr = D.get("ズームの確かめ") or {}
        w.progress("床を合わせる", 100, f"調整を当てました（{u['方法']}、自動との違い 中央値 {u['自動との違い_マス']['中央値']} マス）"
                   + (f"。ズームの計算との食い違い 四隅で最大 {zr['四隅の最大_前']:.2f} マス" if zr.get("四隅の最大_前") is not None else ""), done=True)
    except Exception as ex:
        w.progress("床を合わせる", 0, "失敗", error=str(ex)); raise


def main():
    ap = argparse.ArgumentParser(description="床のマスを映像から自動で合わせる")
    ap.add_argument("--work", help="作品の曲名（projects/<曲>/ を使う。無ければ --video を使う）")
    ap.add_argument("--video"); ap.add_argument("--out"); ap.add_argument("--check", help="確認画像")
    ap.add_argument("--bg", help="人のいない部屋の画像（あれば動画を読まない。無いパスを与えると作って保存する）")
    ap.add_argument("--room-x", type=float, default=DEFAULT_ROOM["x"], help="左右の壁の x（マス）")
    ap.add_argument("--room-back", type=float, default=DEFAULT_ROOM["back"], help="奥の壁の y（マス）")
    ap.add_argument("--compare", default=str(TOOLS / "映像と図の対応.json"), help="比べる H（確認画像に重ね、ずれを出す）")
    ap.add_argument("--apply", action="store_true", help="--work と一緒に: 床の調整.json（焦点・部屋・角。対象=寄/引/確かめ と 時刻）を床.json に当てる")
    ap.add_argument("--sync-checks", action="store_true", help="--work と一緒に: 床の確かめの答え.json を 正解データ/床の確かめ.json に写す")
    a = ap.parse_args()
    room = {"x": a.room_x, "back": a.room_back}
    if a.work and (a.apply or a.sync_checks or not (a.video or a.out or a.bg or a.check)):
        try: return work_main(a)
        except FileNotFoundError as ex:
            if a.apply: raise
            print("作品がないので --video を使います:", a.work)

    work = None
    if a.work:
        try:
            from project import Work
            work = Work(a.work)
        except FileNotFoundError:
            print("作品がないので --video を使います:", a.work)
    video = Path(a.video) if a.video else (work.video() if work else None)
    out = Path(a.out) if a.out else (work.path("床.json") if work else None)
    if out is None or (video is None and not (a.bg and os.path.exists(a.bg))):
        ap.error("--work か、--video と --out が必要です")

    def run():
        if a.bg and os.path.exists(a.bg): I = np.asarray(Image.open(a.bg).convert("RGB"))
        else:
            print("人のいない部屋を作っています（CPU の ffmpeg）:", video)
            I = empty_room(video)
            if a.bg: Image.fromarray(I).save(a.bg)
        D = auto_floor(I, room)
        D["自動"]["動画"] = str(video) if video else None
        json.dump(json_safe(D), open(out, "w"), ensure_ascii=False, indent=1, allow_nan=False); print("書き出しました:", out)
        c, A = D["camera"], D["自動"]
        print(f"焦点 {c['f']:.0f}px（横の画角 {c['横の画角_deg']:.0f}°）下向き {c['pitch_deg']:.2f}° 向き {c['yaw_deg']:.2f}° 高さ {c['height']:.2f}マス "
              f"位置 x={c['x']:+.2f} y={c['y']:+.2f}")
        print("焦点距離:", A["焦点距離"]["理由"], "信頼度", A["焦点距離"]["信頼度"])
        print("床の端:", A["床の端"], "信頼度", A["床の端の信頼度"], "合い方", A["床の端との合い方_px"])
        ref = None
        if a.compare and os.path.exists(a.compare):
            ref = np.array(json.load(open(a.compare))["H"])
            e, P = compare(np.array(D["H"]), ref, room)
            top, bot = D["部屋"]["映像のある行"]; vis = (P[:, 1] >= top) & (P[:, 1] < bot) & (P[:, 0] >= 0) & (P[:, 0] < I.shape[1])
            print(f"今の H とのずれ（{len(e)}点）: 中央値 {np.median(e):.3f} マス、最大 {e.max():.3f} マス ／ "
                  f"映像に写る {vis.sum()}点: 中央値 {np.median(e[vis]):.3f}、最大 {e[vis].max():.3f}")
        if a.check:
            img = Image.fromarray(I); d = ImageDraw.Draw(img); size = img.size; tb = D["部屋"]["映像のある行"]
            if ref is not None: draw_grid(d, ref, size, "magenta", tb, room=room)
            draw_grid(d, np.array(D["H"]), size, "yellow", tb, sub=0.5, room=room)
            for s in A["縦の線_px"]: d.line(s, fill="cyan", width=3)
            d.text((20, tb[0] + 10), "yellow: auto grid (0.5 sub-lines)  magenta: current H  cyan: vertical lines used for focal length", fill="white")
            Path(a.check).parent.mkdir(parents=True, exist_ok=True); img.save(a.check); print("確認画像:", a.check)
        return D

    if work:
        with work.timer("4 床", 装置="CPU") as tm:
            D = run(); tm["焦点距離"] = round(D["camera"]["f"], 1)
    else:
        run()


if __name__ == "__main__":
    main()
