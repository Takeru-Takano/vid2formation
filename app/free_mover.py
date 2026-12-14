#!/usr/bin/env python3
"""完成動画の図の点の位置（render_video.py から使う。2026-12-09 一人だけ動ける を足すときに render_video.py から分けた）

positions(D, F, t, free) … 時刻 t の点 {id: (x, y, 濃さ)}。形の間は加減速つきの直線（前の render_video.py と同じ）。
一人だけ動ける（本体のトップの free: [{id, t0, t1, by, at, kind:"動ける", note}]）: 形の中にいるが振りをせず歩く人。
  動ける間、その人の点は映像の足元（{名前}_追跡.json の枠の足元を 床.json の H で床のマスに直した物）を追う。
  ・足元に使うコマ: 「見えている」で枠があるコマ。手前の人に足が隠れている枠（段階6 の Feet.occluder と同じ判定）は、
    体の点があれば靴底（段階6 と同じ: 足の点の一番下 + r×胴の長さ）、無ければ使わない。「隠れている」・画面の外も使わない
  ・使うコマの足元を --smooth 秒の中央値でならし、使えないコマ（枠が無い所）は前後を時刻で直線に結ぶ（両端の外は端の位置）
  ・境目で飛ばないよう、動ける区間の最初と最後の blend 秒（区間の長さの半分まで）は、形の点 ↔ 足元の点 を加減速つきで混ぜる
"""
import json
from pathlib import Path
import numpy as np

try:
    from common import open  # noqa: F401  Windows でも UTF-8 で読む
except ImportError:  # pipeline/ から読まれたとき
    import sys; sys.path.insert(0, str(Path(__file__).resolve().parent)); from common import open  # noqa: E402,F401

FOOT = [15, 24, 20, 22, 16, 25, 21, 23]  # 足首・かかと・親指・小指（Halpe26、左右。段階6 と同じ）


def ease(x):
    return 2 * x * x if x < 0.5 else 1 - (-2 * x + 2) ** 2 / 2


def base_positions(D, F, t):
    """形の点（前の render_video.py の positions と同じ）。F は start 順の formations"""
    out = {}
    if not F:
        return out
    hold = None; fr = to = None; a = 0
    if t <= F[0]["start"]:
        hold = F[0]
    else:
        for i, f in enumerate(F):
            if f["start"] <= t <= f["end"]:
                hold = f; break
            if i + 1 < len(F) and f["end"] < t < F[i + 1]["start"]:
                fr, to = f, F[i + 1]; a = (t - f["end"]) / (to["start"] - f["end"]); break
        else:
            hold = F[-1]
    for d in D["dancers"]:
        k = d["id"]
        if hold:
            p = hold["pos"].get(k)
            fade = any(x["id"] == k and x.get("薄く") and x["t0"] - 1e-6 <= t <= x["t1"] + 1e-6 for x in (D.get("offscreen") or []))
            if p: out[k] = (p[0], p[1], 0.35 if fade else 1.0)  # 2026-12-08 使用者 C4「薄くする」: 区間の途中で画面の外の人は薄く
            continue
        if any(x["id"] == k and not x.get("薄く") and x["t0"] - 1e-6 <= t <= x["t1"] + 1e-6 for x in (D.get("offscreen") or [])):
            continue  # 2026-12-07 使用者の確認2 B: 移動中に画面の外の時間に入っている人は描かない
        p0, p1, e = fr["pos"].get(k), to["pos"].get(k), ease(a)
        if p0 and p1: out[k] = (p0[0] + (p1[0] - p0[0]) * e, p0[1] + (p1[1] - p0[1]) * e, 1.0)
        elif p0: out[k] = (p0[0], p0[1], 1 - a)
        elif p1: out[k] = (p1[0], p1[1], a)
    return out


def _iou(p, q):
    w = min(p[2], q[2]) - max(p[0], q[0]); h = min(p[3], q[3]) - max(p[1], q[1])
    if w <= 0 or h <= 0: return 0.0
    u = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - w * h
    return w * h / u if u > 0 else 0.0


class FreeFeet:
    """動ける区間ごとの足元（床のマス）の時刻の列。apply(t, out) で positions の結果を書き換える"""

    def __init__(self, D, track_dir, h_path=None, kp_path=None, smooth=0.3, blend=0.5, log=print):
        self.blend = blend; self.items = []; self.stats = []
        free = [x for x in (D.get("free") or []) if x.get("kind", "動ける") == "動ける" and x.get("by") != "AI案"]  # AI案（使用者が確定していない）は使わない（2026-12-09 朝）
        if not free: return
        track_dir = Path(track_dir)
        hp = Path(h_path) if h_path else track_dir / "床.json"
        if not hp.exists():
            log(f"  動ける人: 床.json がありません（{hp}）→ 形の点のまま"); return
        H = np.asarray(json.load(open(hp))["H"], float)
        # カメラが動く曲は、そのコマの時刻の床の対応（pipeline/floor_map.py。カメラ.json が無い・動かないなら H のまま。2026-12-09 案 A）
        import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parent / "pipeline"))
        import floor_map
        FM = floor_map.load(hp.parent, floor_path=hp)
        FM = FM if FM is not None and FM.moving else None
        grid = lambda u, v, tt=None: (lambda h: h[:2] / h[2])((FM.H_at(tt) if FM is not None else H) @ np.array([u, v, 1.0]))
        nm = {d["id"]: d["name"] for d in D["dancers"]}
        TRK = {}
        for n in nm.values():
            p = track_dir / f"{n}_追跡.json"
            if p.exists(): J = json.load(open(p)); TRK[n] = (np.asarray(J["t"], float), J["box"], J["state"])
        KP = None
        if kp_path and Path(kp_path).exists():
            Z = np.load(kp_path); KP = (Z["t"], Z["kp"], Z["box"])

        def kp_of(tt, b):
            if KP is None: return None
            zt, zk, zb = KP
            i = int(np.clip(np.searchsorted(zt, tt), 1, len(zt) - 1)); i = i - 1 if abs(zt[i - 1] - tt) < abs(zt[i] - tt) else i
            if abs(zt[i] - tt) > 0.06: return None
            best = max(((_iou(b, zb[i, s]), s) for s in range(zb.shape[1]) if not np.isnan(zb[i, s, 0])), default=(0, -1))
            return zk[i, best[1]] if best[0] >= 0.5 else None

        def torso(K, th=0.5):
            if min(K[[5, 6, 11, 12], 2]) < th: return None
            return float(np.hypot(*((K[5, :2] + K[6, :2]) / 2 - (K[11, :2] + K[12, :2]) / 2)))

        def low(K, th=0.6):
            v = [K[i, 1] for i in FOOT if K[i, 2] >= th]
            return float(max(v)) if v else None

        def occluder(n, i, b):
            others = [TRK[m][1][i] for m in TRK if m != n and i < len(TRK[m][1]) and TRK[m][1][i] and TRK[m][2][i] in ("見えている", "隠れている")]
            fr = [r for r in others if r[3] > b[3] + 8 and r[1] < b[3] and min(r[2], b[2]) - max(r[0], b[0]) > 0.25 * (b[2] - b[0])]
            return min(fr, key=lambda r: r[3]) if fr else None

        rr_cache = {}

        def rr(n):
            """靴底までの差（胴の長さに対する割合。段階6 と同じく、足が隠れていない見えているコマの中央値。30 コマ未満なら 0.11）"""
            if n in rr_cache: return rr_cache[n]
            t, bx, st = TRK[n]; R = []
            if KP is not None:
                for i in range(0, len(t), 3):  # 間引いて数える（速さのため）
                    b = bx[i]
                    if not b or st[i] != "見えている" or occluder(n, i, b) is not None: continue
                    K = kp_of(float(t[i]), b)
                    if K is None: continue
                    L = torso(K); v = low(K)
                    if L and v is not None: R.append((b[3] - v) / L)
            rr_cache[n] = float(np.median(R)) if len(R) >= 30 else 0.11; return rr_cache[n]

        for x in free:
            n = nm.get(x["id"])
            if n not in TRK:
                log(f"  動ける人: {n} の追跡がありません → 形の点のまま"); continue
            t, bx, st = TRK[n]; ix = np.where((t >= x["t0"] - 1e-6) & (t <= x["t1"] + 1e-6))[0]
            ts, ps = [], []; n_sole = n_skip = 0
            for i in ix:
                b = bx[i]
                if not b or st[i] != "見えている": n_skip += 1; continue
                u = (b[0] + b[2]) / 2
                if occluder(n, i, b) is not None:
                    K = kp_of(float(t[i]), b); L = torso(K) if K is not None else None; v = low(K) if K is not None else None
                    if not L or v is None: n_skip += 1; continue
                    p = grid(u, max(v + rr(n) * L, b[3]), float(t[i])); n_sole += 1
                else:
                    p = grid(u, b[3], float(t[i]))
                ts.append(float(t[i])); ps.append(p)
            if not ts:
                log(f"  動ける人: {n} {x['t0']:.2f}〜{x['t1']:.2f} 秒に使える足元がありません → 形の点のまま"); continue
            ts = np.asarray(ts); ps = np.asarray(ps, float)
            if smooth > 0:
                h = smooth / 2
                ps = np.array([np.median(ps[(ts >= s - h) & (ts <= s + h)], axis=0) for s in ts])
            self.items.append((x["id"], float(x["t0"]), float(x["t1"]), ts, ps))
            st_ = {"名前": n, "t0": x["t0"], "t1": x["t1"], "コマ": int(len(ix)), "足元": int(len(ts)), "靴底": n_sole, "使わない": n_skip}
            self.stats.append(st_)
            log(f"  動ける人: {n} {x['t0']:.2f}〜{x['t1']:.2f} 秒 足元 {len(ts)}/{len(ix)} コマ（靴底 {n_sole}・枠なし／隠れ {n_skip} は前後を結ぶ）")

    def feet(self, d, t):
        """動ける区間の中なら (足元 x, y, 混ぜる重み 0〜1)。外なら None"""
        for k, t0, t1, ts, ps in self.items:
            if k != d or not (t0 - 1e-9 <= t <= t1 + 1e-9): continue
            f = (float(np.interp(t, ts, ps[:, 0])), float(np.interp(t, ts, ps[:, 1])))
            B = min(self.blend, (t1 - t0) / 2); w = 1.0
            if B > 0 and t < t0 + B: w = ease((t - t0) / B)
            elif B > 0 and t > t1 - B: w = ease((t1 - t) / B)
            return f[0], f[1], w
        return None

    def apply(self, t, out):
        for d in {it[0] for it in self.items}:
            q = self.feet(d, t)
            if q is None: continue
            fx, fy, w = q; b = out.get(d)
            if b: out[d] = (b[0] + (fx - b[0]) * w, b[1] + (fy - b[1]) * w, b[2] + (1.0 - b[2]) * w)
            elif w > 0: out[d] = (fx, fy, w)
        return out


def positions(D, F, t, free=None):
    out = base_positions(D, F, t)
    return free.apply(t, out) if free is not None and free.items else out
