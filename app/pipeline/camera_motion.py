#!/usr/bin/env python3
"""製品の段「カメラの動き」（段階4 床 の前。2026-12-09 案 A）: カメラのズーム・ずれをコマごとに測り、projects/<曲>/カメラ.json に書く。

ねらい: 床は 1 回（ズームの端で）合わせるだけにし、カメラの動きはコマごとに自動で打ち消す（floor_map.py が使う）。
曲ごとに作り分けない。カメラが動いているかは、測った結果から自動で見分ける（下の「判定」。sample_song＝定点 → 動いていない、で答え合わせ）。

やり方（tasks/goodnight/2026-12-09/zoom_probe.py を下地にした）:
  1. --step 秒（既定 0.25）ごとのコマを半分の大きさの白黒にし、人の枠（人.npz の box）を隠した背景だけを使う。
  2. 基準のコマ（人が少なく、背景の手がかり（ORB の点）が多いコマ）に対する相似変換 C(t)（拡大率・回転・ずれ）を、
     ORB の対応＋RANSAC で求める。合った点が少なければ ECC（一つ前の値から始める）。それでも駄目なら「測れない」。
  3. 測れないコマ（題名の絵・暗い画面）は前後の測れた値を時刻で結ぶ（端は近い方の値）。
  4. 判定: 拡大率の振れ（5〜95%の幅）が 1% 以上、または画面の隅のずれが 5px 以上のコマが 2 秒以上続く → 動いている。
     測れたコマが半分未満なら「分からない」（動いていないとして扱い、理由を書く）。
     1% は 1920px の画面の隅で約 10px（足元の位置で 0.1 マスほど）、5px は ORB の合わせの揺れ（定点で 1px 未満）より十分大きい値。
  5. ズームの端の候補: 一番寄っている時刻と一番引いている時刻（拡大率が端から 0.5% 以内で続く区間の真ん中）。

出力 projects/<曲>/カメラ.json:
  t[i], C[i]（2×3。基準のコマの画素 → 時刻 t の画素）, 合った点[i], 測り方[i]（ORB/ECC/補い）, 拡大率[i]、基準の時刻、間隔、映像の大きさ、
  動いているか（true/false）, 判定（理由・数・閾値）, ズームの端の候補 {寄: {t, 拡大率, 区間}, 引: {...}}, 動いている区間 [[t0, t1], ...]
  （floor_map.py が床の基準から足す C_直し・直し も同じファイルに入る）

使い方: python pipeline/camera_motion.py --work <曲> [--step 0.25]
"""
import argparse, json, sys, time
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from project import Work, json_safe  # noqa: E402
from common import open  # noqa: E402

JOB = "カメラの動き"; STAGE = "3.9 カメラの動き"
SCALE = 0.5          # 測るときの縮小
MIN_INLIERS = 40     # ORB の合った点がこれ未満なら ECC へ
# 判定の閾値（理由は上の説明）
ZOOM_RANGE = 0.01    # 拡大率の振れ 1%
SHIFT_PX = 5.0       # 画面の隅のずれ 5px
SHIFT_SEC = 2.0      # それが 2 秒以上続く
MEASURED_MIN = 0.5   # 測れたコマの割合
END_TOL = 0.005      # ズームの端: 拡大率が端から 0.5% 以内


def mask_people(shape, boxes, pad=10):
    m = np.full(shape, 255, np.uint8)
    for b in boxes:
        if not np.isfinite(b).all(): continue
        x0, y0, x1, y1 = (np.asarray(b) * SCALE).astype(int)
        m[max(0, y0 - pad):max(0, y1 + pad), max(0, x0 - pad):max(0, x1 + pad)] = 0
    return m


def sim_params(C):
    """2×3 の相似変換 → (拡大率, 回転[rad], tx, ty)"""
    return float(np.hypot(C[0, 0], C[1, 0])), float(np.arctan2(C[1, 0], C[0, 0])), float(C[0, 2]), float(C[1, 2])


def corner_shift(C, W, H, C0=None):
    """画面の四隅が C で（C0 からみて）何 px 動くか（一番大きい隅）"""
    P = np.array([[0, 0, 1], [W, 0, 1], [W, H, 1], [0, H, 1]], float)
    A = P @ np.asarray(C).T; B = P[:, :2] if C0 is None else P @ np.asarray(C0).T
    return float(np.max(np.hypot(*(A - B).T)))


def runs(mask):
    """True が続く所の [始め, 終わり]（添え字、両端を含む）"""
    out, s = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and s is None: s = i
        if not v and s is not None: out.append((s, i - 1)); s = None
    return out


def judge(T, C, ok, W, H, step):
    """カメラが動いているか。戻り値 (動いているか, 判定の dict)"""
    n = len(T); frac = float(np.mean(ok)) if n else 0.0
    th = {"拡大率の振れ": ZOOM_RANGE, "隅のずれ_px": SHIFT_PX, "続く秒数": SHIFT_SEC, "測れた割合の下限": MEASURED_MIN}
    if n == 0 or frac < MEASURED_MIN:
        return False, {"結果": "分からない", "理由": f"測れたコマが {frac:.0%} しかないので、動いていないとして扱う（床は 1 つの H のまま）", "測れた割合": round(frac, 3), "閾値": th}
    S = np.array([sim_params(c)[0] for c in C]); Sm = S[ok]
    z = float(np.percentile(Sm, 95) / np.percentile(Sm, 5) - 1)
    Cmed = np.median(np.asarray(C)[ok], axis=0)
    d = np.array([corner_shift(c, W, H, Cmed) for c in C])
    long_ = [(a, b) for a, b in runs((d >= SHIFT_PX) & ok) if (b - a + 1) * step >= SHIFT_SEC]
    sec = float(sum((b - a + 1) * step for a, b in long_))
    info = {"拡大率の振れ": round(z, 4), "隅のずれ_px_95": round(float(np.percentile(d[ok], 95)), 2), "隅のずれ_px_最大": round(float(d[ok].max()), 2),
            "続いたずれの秒数": round(sec, 2), "測れた割合": round(frac, 3), "閾値": th}
    why = []
    if z >= ZOOM_RANGE: why.append(f"拡大率が {z * 100:.1f}% 振れる（{ZOOM_RANGE * 100:.0f}% 以上）")
    if long_: why.append(f"画面の隅が {SHIFT_PX:g}px 以上ずれるコマが {SHIFT_SEC:g} 秒以上続く所がある（合わせて {sec:.1f} 秒）")
    if why: return True, {"結果": "動いている", "理由": "・".join(why), **info}
    return False, {"結果": "動いていない", "理由": f"拡大率の振れ {z * 100:.2f}%（{ZOOM_RANGE * 100:.0f}% 未満）、隅のずれ 95% {info['隅のずれ_px_95']}px、続いたずれ {sec:.1f} 秒", **info}


def zoom_ends(T, S, ok):
    """一番寄っている・一番引いている時刻の候補（拡大率が端から END_TOL 以内で続く区間の真ん中）"""
    Ls = np.log(np.where(ok, S, np.nan)); out = {}
    for key, k in (("寄", int(np.nanargmax(Ls))), ("引", int(np.nanargmin(Ls)))):
        near = np.abs(Ls - Ls[k]) < END_TOL
        a = k; b = k
        while a > 0 and (near[a - 1] or not ok[a - 1]): a -= 1
        while b < len(T) - 1 and (near[b + 1] or not ok[b + 1]): b += 1
        out[key] = {"t": round(float((T[a] + T[b]) / 2), 2), "拡大率": round(float(S[k]), 4), "区間": [round(float(T[a]), 2), round(float(T[b]), 2)]}
    return out


def moving_spans(T, C, W, H, step, speed_px=2.0, min_sec=1.0):
    """隅の速さ（2 秒の間の動き ÷ 2 秒。合わせの揺れを均す）が speed_px px/秒 を超える所（min_sec 秒以上）。ランダムな一例はここから選ぶ"""
    w = max(1, int(round(2.0 / step)))
    if len(T) <= w: return []
    d = np.array([corner_shift(C[i + w], W, H, C[i]) for i in range(len(T) - w)]) / (w * step)
    out = []
    for a, b in runs(d > speed_px):
        if (b - a + 1) * step < min_sec: continue
        s, e = round(float(T[a]), 2), round(float(T[b + w]), 2)
        if out and s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)  # 重なる区間はつなぐ
        else: out.append([s, e])
    return out


def measure(video, npz, step=0.25, progress=None):
    """動画のカメラの動きを測る → カメラ.json の中身（dict）"""
    prog = progress or (lambda pct, msg: print(f"{pct:.0f}% {msg}", flush=True))
    Z = np.load(npz, allow_pickle=True) if npz and Path(npz).exists() else None
    ZT, ZB, ZN = (Z["t"], Z["box"], Z["n"]) if Z is not None else (None, None, None)
    cap = cv2.VideoCapture(str(video)); fps = cap.get(cv2.CAP_PROP_FPS); nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dur = nf / fps; T = np.round(np.arange(0, dur - 1.0 / fps, step), 3)
    want = {int(round(t * fps)): i for i, t in enumerate(T)}
    G = [None] * len(T); M = [None] * len(T); people = np.zeros(len(T), int)
    k = 0; t0 = time.time()
    while True:  # 順に読む（途中への移動は遅いので）
        if k > max(want): break
        if k in want:
            ok_, fr = cap.read()
            if not ok_: break
            i = want[k]; g = cv2.cvtColor(cv2.resize(fr, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            boxes = []
            if ZT is not None:
                j = int(np.argmin(np.abs(ZT - T[i])))
                if abs(ZT[j] - T[i]) < 0.2: boxes = ZB[j][:int(ZN[j])]; people[i] = int(ZN[j])
            G[i] = g; M[i] = mask_people(g.shape, boxes)
            if i % 40 == 0: prog(30 * i / len(T), f"コマを読んでいます {i}/{len(T)}")
        elif not cap.grab(): break
        k += 1
    cap.release()
    print(f"  読んだ {sum(g is not None for g in G)}/{len(T)} コマ（{time.time() - t0:.0f} 秒）", flush=True)
    orb = cv2.ORB_create(3000); bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    KD = [None] * len(T)

    def feats(i):
        if KD[i] is None and G[i] is not None:
            kp, de = orb.detectAndCompute(G[i], M[i]); KD[i] = (kp, de)
        return KD[i]
    # 基準のコマ: 4 秒おきの候補のうち、動画全体から選んだ 16 コマと一番多く合うコマ（題名の絵のような、ほかと合わないコマを選ばない。
    # 2026-12-09 sample_song で題名の絵（手がかりの点が一番多い）を選び、測れたコマが 2% になった）
    def match(kd0, kd1):
        if kd0[1] is None or kd1[1] is None or len(kd1[0]) < MIN_INLIERS: return None, 0
        mt = sorted(bf.match(kd0[1], kd1[1]), key=lambda x: x.distance)[:800]
        if len(mt) < MIN_INLIERS: return None, 0
        A = np.float32([kd0[0][x.queryIdx].pt for x in mt]); B = np.float32([kd1[0][x.trainIdx].pt for x in mt])
        Mm, inl = cv2.estimateAffinePartial2D(A, B, method=cv2.RANSAC, ransacReprojThreshold=2.0)
        return (Mm, int(inl.sum())) if Mm is not None else (None, 0)
    cand = [i for i in range(0, len(T), max(1, int(round(4.0 / step)))) if G[i] is not None and G[i].mean() > 15]
    if not cand: raise RuntimeError("明るいコマがありません")
    probe = [cand[int(k)] for k in np.linspace(0, len(cand) - 1, min(16, len(cand)))]
    PK = {i: orb.detectAndCompute(G[i], M[i]) for i in set(probe) | set(cand)}
    def score(i):
        r = [match(PK[i], PK[j])[1] for j in probe if j != i]
        return (sum(x >= MIN_INLIERS for x in r), sum(r))
    prog(31, f"基準のコマを選んでいます（候補 {len(cand)}）")
    ref = max(cand, key=score); KD[ref] = PK[ref]; del PK
    k0, d0 = feats(ref)
    C = [None] * len(T); NIN = np.zeros(len(T), int); HOW = ["補い"] * len(T); prev = np.array([[1, 0, 0], [0, 1, 0]], float)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
    for i in range(len(T)):
        if i % 40 == 0: prog(30 + 65 * i / len(T), f"背景を合わせています {i}/{len(T)}")
        if G[i] is None: continue
        Ms = None
        if G[i].mean() > 15:
            kd1 = feats(i) if i == ref else orb.detectAndCompute(G[i], M[i])
            Mm, n_in = match((k0, d0), kd1)
            if Mm is not None and n_in >= MIN_INLIERS: Ms, NIN[i], HOW[i] = Mm, n_in, "ORB"
            if Ms is None:  # ECC（一つ前の値から、さらに半分の大きさで。相似に近い affine で求めて相似に直す）
                try:
                    wm = prev.astype(np.float32).copy(); wm[:, 2] *= SCALE * 0.5
                    g0, g1, m0 = (cv2.resize(x, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for x in (G[ref], G[i], M[ref]))
                    cc, wm = cv2.findTransformECC(g0, g1, wm, cv2.MOTION_AFFINE, crit, m0, 3)
                    wm[:, 2] *= 2  # 半分の大きさの画素 → 測る大きさの画素
                    if cc > 0.6:
                        s = np.sqrt(abs(np.linalg.det(wm[:, :2]))); th = np.arctan2(wm[1, 0] - wm[0, 1], wm[0, 0] + wm[1, 1])
                        Ms = np.array([[s * np.cos(th), -s * np.sin(th), wm[0, 2]], [s * np.sin(th), s * np.cos(th), wm[1, 2]]]); HOW[i] = "ECC"
                except cv2.error:
                    pass
        if Ms is not None:
            Cf = np.array(Ms, float); Cf[:, 2] /= SCALE; C[i] = Cf; prev = Cf  # 半分の大きさ → 元の画素
    ok = np.array([c is not None for c in C])
    if not ok.any(): raise RuntimeError("どのコマも背景を合わせられませんでした")
    # 測れないコマは前後を時刻で結ぶ
    idx = np.where(ok)[0]; Pm = np.array([C[i].ravel() for i in idx])
    full = np.stack([np.interp(T, T[idx], Pm[:, c]) for c in range(6)], 1).reshape(-1, 2, 3)
    S = np.array([sim_params(c)[0] for c in full])
    moving, why = judge(T, full, ok, W, H, step)
    out = {"説明": "カメラの動き（camera_motion.py）。C[i] は 基準のコマの画素 → 時刻 t[i] の画素 の相似変換（2×3）。floor_map.py が使う",
           "動画": str(video), "基準の時刻": float(T[ref]), "間隔": step, "映像の大きさ": [W, H],
           "動いているか": bool(moving), "判定": why,
           "ズームの端の候補": zoom_ends(T, S, ok) if moving else None,
           "動いている区間": moving_spans(T, full, W, H, step) if moving else [],
           "t": [float(x) for x in T],
           "C": [[[round(float(v), 7) for v in r[:2]] + [round(float(r[2]), 3)] for r in c] for c in full],
           "拡大率": [round(float(s), 5) for s in S], "合った点": [int(x) for x in NIN], "測り方": HOW}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True); ap.add_argument("--step", type=float, default=0.25)
    ap.add_argument("--out", help="書く場所（既定: projects/<曲>/カメラ.json）")
    a = ap.parse_args()
    w = Work(a.work)
    run(w, a.step, out=Path(a.out) if a.out else None)


def run(w, step=0.25, out=None, job=JOB):
    """作品 w のカメラの動きを測って カメラ.json を書く（align_floor.py からも呼ぶ）"""
    try:
        w.progress(job, 0, "カメラの動きを測っています")
        with w.timer(STAGE, 装置="CPU") as tm:
            D = measure(w.video(), w.path("人.npz"), step, progress=lambda p, m: w.progress(job, p, m))
            tm["コマ数"] = len(D["t"])
            p = out or w.path("カメラ.json")
            old = None
            if p.exists():
                try: old = json.load(open(p))
                except ValueError: old = None
            json.dump(json_safe(D), open(p, "w"), ensure_ascii=False, indent=0, allow_nan=False)
        j = D["判定"]; e = D.get("ズームの端の候補") or {}
        msg = f"カメラは{j['結果']}（{j['理由']}）" + (f"。寄った端の候補 {e['寄']['t']:.1f} 秒（{e['寄']['拡大率']}）、引いた端 {e['引']['t']:.1f} 秒（{e['引']['拡大率']}）" if e else "")
        print(msg, flush=True)
        if old is not None and w.path("床.json").exists():  # 床の基準があれば直しを作り直す
            try:
                import floor_map
                floor_map.bake(w.dir)
            except Exception as ex:
                print("  床の基準からの直しを作り直せませんでした:", ex)
        if out is None: w.stage_done(STAGE, 動いているか=D["動いているか"], 理由=j["理由"])
        if job == JOB: w.progress(job, 100, msg, done=True)
        return D
    except Exception as ex:
        if job == JOB: w.progress(job, 0, "失敗", error=f"{type(ex).__name__}: {ex}")
        raise


if __name__ == "__main__":
    main()
