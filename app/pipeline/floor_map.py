#!/usr/bin/env python3
"""床の対応（映像の画素 ⇔ 床のマス）を時刻ごとに出す共通の部品（2026-12-09 案 A）。

  from 床の対応 import load
  fm = load(作品のフォルダ)            # 床.json（と、あれば カメラ.json）
  x, y = fm.to_floor(t, u, v)          # 時刻 t の画素 (u, v) → マス
  u, v = fm.to_pixel(t, x, y)          # マス → 時刻 t の画素
  H = fm.H_at(t)                       # 時刻 t の H（画素 → マス、3×3）

カメラ.json が無い・「動いているか」が false なら、どの時刻も 床.json の H そのまま（今までとまったく同じ計算）。
カメラが動いているとき:
  C(t) = カメラ.json の相似変換（基準のコマの画素 → 時刻 t の画素。間は時刻で結ぶ）
  床.json の H は 床.json の「時刻」t0 のコマで合わせた物（無ければ カメラの基準の時刻）
  H_基準 = H · C(t0)、H(t) = H_基準 · C(t)⁻¹
床の基準（床.json の「カメラの基準」= [{元: 寄/引/確かめ, t, H}]）が 2 つ以上あるとき:
  各基準で、C(t) で計算した H と使用者が合わせた H の食い違い（四隅、マス）を出す。
  0.25 マスより大きければ、C(t) を基準に合うように直す（拡大率の目盛り合わせ）:
    各基準 i で、使用者の床から「基準のコマ → そのコマ」の本当の相似変換 S_i を床の点から求め、E_i = S_i · C(t_i)⁻¹（測った C の残り）とする。
    E を（拡大率の対数, 回転, ずれ x, ずれ y）に分け、測った拡大率の対数を軸に基準どうしを直線で結ぶ（外は端の値）。C_直し(t) = E(t) · C(t)。
  bake(作品のフォルダ) が、この直しを カメラ.json の C_直し と 直し、床.json の ズームの確かめ に書く（画面の JS は C_直し を使う。同じ計算）。
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from common import open  # noqa: E402

TOL = 0.25  # マス。食い違いがこれより大きければ直す


def _C3(C):
    return np.vstack([np.asarray(C, float), [0.0, 0.0, 1.0]])


def _proj(Hm, x, y):
    h = Hm @ np.array([x, y, 1.0]); return h[:2] / h[2]


def _params(E):
    s = float(np.hypot(E[0, 0], E[1, 0])); return np.array([np.log(s), np.arctan2(E[1, 0], E[0, 0]), E[0, 2], E[1, 2]])


def _from_params(p):
    s = np.exp(p[0]); c, n = s * np.cos(p[1]), s * np.sin(p[1])
    return np.array([[c, -n, p[2]], [n, c, p[3]], [0, 0, 1.0]])


def _fit_sim(A, B):
    """A → B の相似変換（最小二乗）3×3"""
    M = []; r = []
    for (x, y), (u, v) in zip(A, B):
        M.append([x, -y, 1, 0]); r.append(u); M.append([y, x, 0, 1]); r.append(v)
    a, b, tx, ty = np.linalg.lstsq(np.array(M, float), np.array(r, float), rcond=None)[0]
    return np.array([[a, -b, tx], [b, a, ty], [0, 0, 1.0]])


def room_of(floor):
    R = floor.get("部屋") or {}
    return float(R.get("左右の壁_x", 6.5)), float(R.get("奥の壁_y", 4.0))


def corners(floor):
    x, back = room_of(floor)
    return [(-x, back), (x, back), (x, 0.0), (-x, 0.0)]


def floor_points(floor, Hm, size, step=0.5):
    """床の上の step マスおきの点のうち、H（画素→マス）のコマの画面に写る点 [(x, y)]"""
    x, back = room_of(floor); W, Hh = size; Hi = np.linalg.inv(Hm); out = []
    sg = np.sign((Hi @ np.array([0.0, back / 2, 1.0]))[2]) or 1.0  # カメラの前の点の w の符号（H の倍率の符号で変わる。floor.html の frontSign と同じ）
    for X in np.arange(-x, x + 1e-6, step):
        for Y in np.arange(-6.0, back + 1e-6, step):
            h = Hi @ np.array([X, Y, 1.0])
            if h[2] * sg <= 0: continue
            u, v = h[:2] / h[2]
            if 0 <= u < W and 0 <= v < Hh: out.append((float(X), float(Y)))
    return out


def discrepancy(floor, H_pred, H_user, size):
    """使用者の H（画素→マス）で床の点を画素に戻し、計算した H でマスに直したときのずれ（マス）"""
    Hi = np.linalg.inv(H_user)
    e4 = [float(np.hypot(*(_proj(H_pred, *_proj(Hi, X, Y)) - (X, Y)))) for X, Y in corners(floor)]
    pts = floor_points(floor, H_user, size)
    ep = [float(np.hypot(*(_proj(H_pred, *_proj(Hi, X, Y)) - (X, Y)))) for X, Y in pts]
    return {"四隅_最大": round(max(e4), 3), "四隅_平均": round(float(np.mean(e4)), 3),
            "写る床の点_中央値": round(float(np.median(ep)), 3) if ep else None, "写る床の点_最大": round(float(max(ep)), 3) if ep else None}


class FloorMap:
    def __init__(self, floor, cam=None):
        self.floor = floor; self.H0 = np.asarray(floor["H"], float); self.cam = cam
        self.moving = bool(cam and cam.get("動いているか") and cam.get("t"))
        self._Hi0 = None; self._cache = {}; self.report = None
        if not self.moving: return
        self.T = np.asarray(cam["t"], float)
        self.Craw = np.array([_C3(c) for c in cam["C"]])
        self.size = tuple(cam.get("映像の大きさ") or (floor.get("部屋") or {}).get("映像の大きさ") or (1920, 1080))
        self.t0 = float(floor["時刻"]) if floor.get("時刻") is not None else float(cam["基準の時刻"])
        self.Cs = self.Craw
        self.H_ref = self.H0 @ self.C_at(self.t0)
        self.report = self._correct()

    # --- カメラ ---
    def C_at(self, t, Cs=None):
        Cs = self.Cs if Cs is None else Cs
        flat = Cs.reshape(len(Cs), 9)
        return np.array([np.interp(float(t), self.T, flat[:, k]) for k in range(9)]).reshape(3, 3)

    def anchors(self):
        """床の基準 [(元, t, H)]。基準（床.json の H と 時刻）が入っていなければ足す"""
        A = [(a.get("元", "?"), float(a["t"]), np.asarray(a["H"], float)) for a in (self.floor.get("カメラの基準") or []) if a.get("H") is not None]
        if not any(abs(t - self.t0) < 1e-3 for _, t, _ in A): A.insert(0, ("床.json", self.t0, self.H0))
        return A

    def _correct(self):
        A = self.anchors()
        if len(A) < 2: return {"基準の数": len(A), "直した": False, "説明": "床の基準が 1 つなので、測った C(t) をそのまま使う"}
        before = []; pts = []
        for src, t, Hu in A:
            Hp = self.H_ref @ np.linalg.inv(self.C_at(t, self.Craw))
            before.append({"元": src, "t": round(t, 3), **discrepancy(self.floor, Hp, Hu, self.size)})
            # 使用者の床から、基準のコマ → そのコマ の相似変換 S を求める
            P = floor_points(self.floor, Hu, self.size)
            if len(P) < 6: continue
            Hr = np.linalg.inv(self.H_ref); Hui = np.linalg.inv(Hu)
            S = _fit_sim([_proj(Hr, *p) for p in P], [_proj(Hui, *p) for p in P])
            E = S @ np.linalg.inv(self.C_at(t, self.Craw))
            z = float(np.log(np.hypot(*self.C_at(t, self.Craw)[:2, 0])))
            pts.append((z, _params(E), src, t))
        worst = max(b["四隅_最大"] for b in before)
        rep = {"基準の数": len(A), "食い違い_前": before, "四隅の最大_前": worst, "閾値_マス": TOL, "直した": False}
        if worst <= TOL or len(pts) < 2:
            rep["説明"] = f"食い違いは最大 {worst:.2f} マス（{TOL} 以下）なので、測った C(t) をそのまま使う" if worst <= TOL else "床の点が足りず直せなかった"
            return rep
        # 拡大率の対数を軸に、残り E を直線で結ぶ（同じ拡大率の基準は平均）
        pts.sort(key=lambda q: q[0]); Z, P = [], []
        for z, p, _, _ in pts:
            if Z and abs(z - Z[-1]) < 1e-3: P[-1] = (P[-1] * cnt + p) / (cnt + 1); cnt += 1
            else: Z.append(z); P.append(p); cnt = 1
        Z = np.array(Z); P = np.array(P)
        zs = np.log(np.hypot(self.Craw[:, 0, 0], self.Craw[:, 1, 0]))
        Ep = np.stack([np.interp(zs, Z, P[:, k]) for k in range(4)], 1) if len(Z) > 1 else np.repeat(P[:1], len(zs), 0)
        old = (self.Cs, self.H_ref)
        self.Cs = np.array([_from_params(e) @ c for e, c in zip(Ep, self.Craw)])
        self.H_ref = self.H0 @ self.C_at(self.t0); self._cache = {}
        after = [{"元": src, "t": round(t, 3), **discrepancy(self.floor, self.H_at(t), Hu, self.size)} for src, t, Hu in A]
        worst_after = max(b["四隅_最大"] for b in after)
        if worst_after >= worst:  # 2026-12-09 sample_song_2: 引いた端の手前の丸が写真の縁にあり、直すと 1.78→3.04 マスに悪くなった。悪くなるなら直さない
            self.Cs, self.H_ref = old; self._cache = {}
            rep.update({"直さなかった": {"直した後の最大": round(worst_after, 3)},
                        "説明": f"食い違いが最大 {worst:.2f} マスあるが、直すと {worst_after:.2f} マスに悪くなるので、測った C(t) をそのまま使う。"
                                "床の基準の合わせ方（特に写真の縁に置いた丸）を見直すと食い違いが減る見込み"})
            return rep
        rep.update({"直した": True, "食い違い_後": after, "四隅の最大_後": max(b["四隅_最大"] for b in after),
                    "説明": f"食い違いが最大 {worst:.2f} マスで {TOL} より大きいので、拡大率の目盛り（測った C の残り）を床の基準に合わせて直した"})
        return rep

    # --- 床 ---
    def H_at(self, t=None):
        """時刻 t の H（画素 → マス）。カメラが動かないなら 床.json の H そのもの"""
        if not self.moving or t is None: return self.H0
        k = round(float(t), 4); h = self._cache.get(k)
        if h is None:
            h = self.H_ref @ np.linalg.inv(self.C_at(k))
            if len(self._cache) > 20000: self._cache = {}
            self._cache[k] = h
        return h

    def to_floor(self, t, u, v):
        h = self.H_at(t) @ np.array([u, v, 1.0]); return h[:2] / h[2]

    def to_pixel(self, t, x, y):
        if not self.moving:
            if self._Hi0 is None: self._Hi0 = np.linalg.inv(self.H0)
            Hi = self._Hi0
        else: Hi = np.linalg.inv(self.H_at(t))
        h = Hi @ np.array([x, y, 1.0]); return h[:2] / h[2]


def _read(p):
    return json.load(open(p)) if p and Path(p).exists() else None


def load(work_dir, floor_path=None, cam_path=None):
    """作品のフォルダ（か 床.json の場所）から FloorMap を作る。床.json が無ければ None"""
    d = Path(work_dir)
    fp = Path(floor_path) if floor_path else d / "床.json"
    floor = _read(fp)
    if floor is None: return None
    cam = _read(Path(cam_path) if cam_path else d / "カメラ.json")
    return FloorMap(floor, cam)


def bake(work_dir):
    """床の基準から直しを作り、カメラ.json（C_直し・直し）と 床.json（ズームの確かめ）に書く。戻り値: 直しの報告（動かないなら None）"""
    sys.path.insert(0, str(HERE))
    from project import json_safe
    d = Path(work_dir); fm = load(d)
    if fm is None or not fm.moving: return None
    cam = fm.cam; rep = fm.report or {}
    if rep.get("直した"):
        cam["C_直し"] = [[[round(float(v), 7) for v in r[:2]] + [round(float(r[2]), 3)] for r in c[:2]] for c in fm.Cs]
    else: cam.pop("C_直し", None)
    cam["直し"] = {**rep, "床の基準": [[s, round(t, 3)] for s, t, _ in fm.anchors()]}
    json.dump(json_safe(cam), open(d / "カメラ.json", "w"), ensure_ascii=False, indent=0, allow_nan=False)
    fl = fm.floor; fl["ズームの確かめ"] = cam["直し"]
    json.dump(json_safe(fl), open(d / "床.json", "w"), ensure_ascii=False, indent=1, allow_nan=False)
    return rep


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="床の対応を確かめる / 直しを書く")
    ap.add_argument("--work", required=True); ap.add_argument("--bake", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    from project import Work
    w = Work(a.work)
    if a.bake: print(json.dumps(bake(w.dir), ensure_ascii=False, indent=1))
    else:
        fm = load(w.dir); print("動いている" if fm and fm.moving else "動いていない（床.json の H のまま）")
        if fm and fm.report: print(json.dumps(fm.report, ensure_ascii=False, indent=1))
