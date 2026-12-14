#!/usr/bin/env python3
"""製品の段階3「人の登録」（2026-12-05）。段階2（detect_people.py）の 仲間.json に、利用者が名前を付ける。

1. 候補を作る（`--work <曲>`）
   仲間ごとに「最も分かりやすい画像」を3枚選ぶ: ほかの人の枠が重ならない・大きい・画面の端で切れていない・
   見た目が仲間の平均に近い、を点にし、時刻を散らして選ぶ。人の番号は (k, j) = (人.npz のコマ, その中の番号)。
   → projects/<曲>/確認/登録/仲間NN_c.jpg（枠つき・少し広め）、登録の候補.json、確認/登録_一覧.png（目で見る用）
   短い仲間（--min-len 秒未満）は --short で「後ろ」（候補の最後に 短い=true で並べる）か「省く」。
2. 答えを使う（`--work <曲> --apply`）
   登録の答え.json（register.html が書く）を読み、
   - 設定.json の「名前」を書く（答えの名前の並び＝図の d1〜。仲間が1つも付いていない名前は入れない）
   - 登録.json: 同じ名前の仲間をまとめる
   - 見本.json: 1人あたり --n 枚（9）。全員の見本を作る.py と同じ考え方（見た目が平均に近い上位 --top から、
     ほかの人と重ならない・大きいものを、時間を --n 等分して各区切りから1つ。姿勢が前に選んだものと違うものを少し優先）
   - おかしな所を 改善の記録 に（名前の長さの合計が短すぎる人、名前が付かなかった長い仲間、同じ名前の仲間が同じ時刻にいる、
     1つの仲間に2つの名前、一覧に無い名前、仲間が無い名前）。利用者が付けた名前そのものは「利用者の直し」ではないので記録しない。

  python pipeline/register_people.py --work sample_song
  python pipeline/register_people.py --work sample_song --apply
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from project import Work, DEFAULT_NAMES  # noqa: E402
from common import open, font  # noqa: E402
from progress_log import record  # noqa: E402
from verify_utils import render_photo, frame_others  # noqa: E402

STAGE = "3 人の登録"; JOB = "人の登録"
CAND = "登録の候補.json"; ANSWER = "登録の答え.json"; IMG_DIR = "確認/登録"
SPECIAL = ("分からない", "人ではない")
# スコープ2（2026-12-08）: 登録の知らせごとの直し方（登録.json の「知らせ」と 新しく作る画面に出す）
FIX = {
    "同じ名前の仲間が同じ時刻にいる": "同じ名前の仲間のどれかは別の人です。名前を付ける画面でその仲間の写真を見比べ、違う方の名前を付け直すか「分からない」にしてから、もう一度「保存して見本を作る」",
    "1つの仲間に2つの名前": "1 つの仲間に 2 人が混ざっています。多く映っている人の名前にするか「分からない」にして保存し直す（3.5 の確かめで混ざった写真は「ちがう」にする）",
    "名前の長さの合計が短い": "その人の仲間を付け忘れていないか、名前を付ける画面の「まだ誰にも付けていない」を見る。本当に映る時間が短い人ならそのままでよい",
    "名前が付かなかった長い仲間": "長く映っている仲間に名前がありません。写真を見て名前を付けるか、映り込んだ別の人なら「人ではない」にする",
    "仲間が無い名前": "名前の一覧にあるのに、どの仲間にも付いていません。その人の仲間を探して付けるか、出ていない人なら一覧から消す",
    "人が足りないかもしれない": "名前の数より多くの人が映っています。名前を足し忘れていないか、仲間に付け忘れがないかを見る。スタッフなど別の人が映り込むだけなら、そのままでよい",
    "名前の一覧に無い名前": "名前の一覧に足しました。絵文字を付けたいときは名前を付ける画面で直す",
}
# 映り方の分け方（2026-12-05 A5。sample_song の 人.npz の分布で決めた: 0:04〜0:10 の枠の高さの中央値は映像の行の 25%、0:30 以降は 33〜38%）
VIEW_SIZE = (0.28, 0.40)   # 枠の高さ ÷ 映像の行の高さ: これ未満は「奥」、これ以上は「手前」、間は「中」
VIEW_FACE = 0.05           # 肩の左右の差 ÷ 枠の高さ: これ以上は「正面」、−これ以下は「後ろ」、間は「横」
VIEW_CROUCH = 0.28         # 腰から足首までの高さ ÷ 枠の高さ: これ未満は「しゃがむ」（立っていると 0.37〜0.41）
NEAR = 1.0   # 写真のコマを 重なりの少ないコマに替える範囲（選んだコマの前後 秒）
VIEW_AXES = ("大きさ", "向き", "姿勢")


# ---------------------------------------------------------------- 共通
class People:
    """人.npz と かたまり.json・仲間.json をまとめて持つ"""

    def __init__(self, w):
        Z = np.load(w.path("人.npz"))
        self.t, self.frame, self.n = Z["t"], Z["frame"], Z["n"].astype(int)
        self.box, self.kp = Z["box"], Z["kp"]
        F = Z["feat"].astype(np.float32)
        F /= np.linalg.norm(F, axis=-1, keepdims=True) + 1e-9   # NaN はそのまま（無い所）
        self.feat = F
        self.dt = float(Z["step"]) / float(Z["fps"])
        self.W, self.H = int(w.settings.get("幅", 1920)), int(w.settings.get("高さ", 1080))
        self.top = float(w.settings.get("映像の上の行") or 0); self.bottom = float(w.settings.get("映像の下の行") or self.H)
        tracks = json.load(open(w.path("かたまり.json")))["かたまり"]
        self.track = {int(tr["番号"]): [(int(k), int(j)) for k, j in tr["コマ"]] for tr in tracks}
        self.groups = json.load(open(w.path("仲間.json")))["仲間"]
        self.group = {int(g["番号"]): g for g in self.groups}

    def members(self, gids):
        """仲間（の並び）に入っている (k, j) を全部（重なりなし・時刻順）"""
        s = set()
        for g in gids:
            for c in self.group[g]["かたまり"]: s.update(self.track.get(int(c), []))
        return sorted(s)

    def crowd(self, k, j):
        """ほかの人の枠がこの枠にどれだけ入っているか（いちばん多い人の、自分の枠の面積に対する割合）"""
        b = self.box[k, j]
        if np.isnan(b).any(): return 1.0
        ar = max(1.0, (b[2] - b[0]) * (b[3] - b[1])); mx = 0.0
        for i in range(self.n[k]):
            if i == j: continue
            c = self.box[k, i]
            if np.isnan(c).any(): continue
            iw = min(b[2], c[2]) - max(b[0], c[0]); ih = min(b[3], c[3]) - max(b[1], c[1])
            if iw > 0 and ih > 0: mx = max(mx, iw * ih / ar)
        return float(mx)

    def edge(self, k, j):
        """枠が画面（映像の行）の端で切れているか"""
        b = self.box[k, j]
        return bool(b[0] < 3 or b[2] > self.W - 3 or b[1] < self.top + 3 or b[3] > self.bottom - 3)

    def pose(self, k, j):
        """姿勢の形（枠の中での体の点の位置、背の高さで割る）。確からしさが低い点は 0"""
        b = self.box[k, j]; p = self.kp[k, j]
        h = max(1.0, b[3] - b[1]); cx = (b[0] + b[2]) / 2
        v = np.stack([(p[:, 0] - cx) / h, (p[:, 1] - b[1]) / h], 1)
        v[~(p[:, 2] > 0.3)] = 0; v[np.isnan(v)] = 0
        return v.ravel()

    def view(self, k, j):
        """映り方（2026-12-05 A5）: 大きさ（奥・中・手前。枠の高さ ÷ 映像の行の高さ）、向き（正面・横・後ろ。肩の左右の並び）、
        姿勢（立つ・しゃがむ。腰から足首までの高さ ÷ 枠の高さ）。体の点が取れない軸は None"""
        b = self.box[k, j]; p = self.kp[k, j]; h = max(1.0, float(b[3] - b[1]))
        r = h / max(1.0, self.bottom - self.top)
        out = {"大きさ": "奥" if r < VIEW_SIZE[0] else ("手前" if r >= VIEW_SIZE[1] else "中"), "向き": None, "姿勢": None}
        if min(p[5, 2], p[6, 2]) > 0.3:   # Halpe26: 5 左肩・6 右肩。正面を向くと左肩が画面の右に来る
            dx = (p[5, 0] - p[6, 0]) / h
            out["向き"] = "正面" if dx >= VIEW_FACE else ("後ろ" if dx <= -VIEW_FACE else "横")
        if min(p[11, 2], p[12, 2], p[15, 2], p[16, 2]) > 0.3:   # 11・12 腰、15・16 足首
            leg = ((p[15, 1] + p[16, 1]) - (p[11, 1] + p[12, 1])) / 2 / h
            out["姿勢"] = "しゃがむ" if leg < VIEW_CROUCH else "立つ"
        return out

    def score_table(self, items):
        """(k, j) ごとの 似ている度合い・重なり・高さ・端。見た目の無いものは除く"""
        items = [(k, j) for k, j in items if not np.isnan(self.feat[k, j, 0]) and not np.isnan(self.box[k, j, 0])]
        if not items: return [], None, None
        X = np.stack([self.feat[k, j] for k, j in items])
        m = X.mean(0); m /= np.linalg.norm(m) + 1e-9
        return items, X @ m, m


def read_frame(cap, frame):
    import cv2
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame)); ok, fr = cap.read()
    return fr if ok else None


def crop_view(fr, b, P=None, k=None, j=None, max_h=360):
    """枠（緑）と体の点の骨組みを描き、ほかの人の枠の中を暗くして、まわりを少し広めに切り抜く（2026-12-09 確かめの部品.render_photo）"""
    others, j = frame_others(P, k, j, b) if P is not None else ([], j)
    kp = P.kp[k, j] if (P is not None and j is not None) else None
    return render_photo(fr, b, kp, others, dim=others, margin=(0.35, 0.08, 0.05), max_h=max_h)


# ---------------------------------------------------------------- 1. 候補
def best_views(P, gid, n=3):
    items, sim, _ = P.score_table(P.members([gid]))
    if not items: return []
    hs = np.array([P.box[k, j, 3] - P.box[k, j, 1] for k, j in items]); hmax = max(1.0, hs.max())
    rows = []
    for (k, j), s, h in zip(items, sim, hs):
        cr = P.crowd(k, j); ed = P.edge(k, j)
        rows.append((cr > 0.01 or ed, float(s + 0.4 * h / hmax - 3.0 * cr - 0.3 * ed), float(P.t[k]), k, j, cr))
    rows.sort(key=lambda r: (r[0], -r[1]))
    ts = [r[2] for r in rows]; span = max(ts) - min(ts)
    out = []
    # 重ならない画像を先に、時刻を散らして選ぶ（散らせないときは間を縮める）。重なる画像は足りないときだけ
    good = [r for r in rows if not r[0]]
    for pool, gap in [(good, g) for g in (span / 3, 2.0, 0.5, 0.0)] + [(rows, g) for g in (span / 3, 2.0, 0.5, 0.0)]:
        for bad, sc, tt, k, j, cr in pool:
            if len(out) == n: break
            if any((k, j) == (o["k"], o["j"]) for o in out): continue
            if all(abs(tt - o["t"]) >= max(gap, 1e-6) for o in out):
                out.append({"t": round(tt, 3), "k": int(k), "j": int(j), "box": [round(float(v), 1) for v in P.box[k, j]],
                            "点": round(sc, 3), "重なり": round(cr, 3)})
        if len(out) == n: break
    # 2026-12-09: 選んだコマの前後 NEAR 秒の中で 重なりが一番少ないコマに替える（時刻の散らし方はほぼそのまま。ほかの選んだコマと近すぎる所は避ける）
    for o in out:
        cur = next(r for r in rows if (r[3], r[4]) == (o["k"], o["j"]))
        near = [r for r in rows if abs(r[2] - o["t"]) <= NEAR and (r[3], r[4]) != (o["k"], o["j"])
                and all((r[3], r[4]) != (q["k"], q["j"]) and abs(r[2] - q["t"]) >= 0.3 for q in out if q is not o)]
        if not near: continue
        r = min(near, key=lambda r: (r[5], P.edge(r[3], r[4]), -r[1]))
        if r[5] < cur[5] - 0.02:
            tt, k, j, cr = r[2], r[3], r[4], r[5]
            o.update({"t": round(tt, 3), "k": int(k), "j": int(j), "box": [round(float(v), 1) for v in P.box[k, j]],
                      "点": round(r[1], 3), "重なり": round(cr, 3), "替えた元の重なり": round(cur[5], 3)})
    return sorted(out, key=lambda o: o["t"])


def make_candidates(w, a):
    import cv2
    P = People(w)
    names = w.names() or DEFAULT_NAMES
    w.progress(JOB, 5, "仲間ごとに分かりやすい画像を選んでいる")
    longs, shorts = [], []
    for g in P.groups:
        L = float(g.get("合計の長さ", 0))
        (longs if L >= a.min_len else shorts).append(g)
    use = longs + (shorts if a.short == "後ろ" else [])
    imgdir = w.path(IMG_DIR); imgdir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(w.video()))
    out = []
    for i, g in enumerate(use):
        gid = int(g["番号"]); views = best_views(P, gid)
        mem = P.members([gid])
        for c, v in enumerate(views):
            fr = read_frame(cap, P.frame[v["k"]])
            if fr is None: v["画像"] = None; continue
            rel = f"{IMG_DIR}/仲間{gid:02d}_{c + 1}.jpg"
            cv2.imencode(".jpg", crop_view(fr, v["box"], P, v["k"], v["j"]), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(w.path(rel)))
            v["画像"] = rel
        out.append({"番号": gid, "長さ": round(float(g.get("合計の長さ", 0)), 2), "かたまり数": len(g["かたまり"]),
                    "始め": round(float(P.t[mem[0][0]]), 2) if mem else None, "終わり": round(float(P.t[mem[-1][0]]), 2) if mem else None,
                    "短い": float(g.get("合計の長さ", 0)) < a.min_len, "代表": views})
        w.progress(JOB, 5 + 85 * (i + 1) / max(1, len(use)), f"仲間 {i + 1}/{len(use)}")
    cand = {"説明": "仲間ごとの分かりやすい画像（register_people.py）。長さは秒、代表の (k, j) は 人.npz のコマとその中の番号、画像は作品のフォルダからの相対",
            "短い仲間": {"下限の秒": a.min_len, "扱い": a.short, "数": len(shorts)},
            "仲間": out, "名前の候補": names}
    w._write(CAND, cand)
    w.progress(JOB, 93, "確認の画像を作っている")
    sheet(w, out, w.path("確認") / "登録_一覧.png")
    return cand, len(shorts)


def sheet(w, rows, path):
    import cv2
    from PIL import Image, ImageDraw
    rows = [r for r in rows if r["代表"]]
    if not rows: return None
    TW, TH, L = 170, 300, 170
    img = Image.new("RGB", (L + TW * 3, TH * len(rows)), (25, 25, 25)); dr = ImageDraw.Draw(img)
    f, fs = font(24), font(15)
    for r, g in enumerate(rows):
        dr.text((8, r * TH + 8), f"仲間 {g['番号']}", font=f, fill=(255, 255, 0))
        dr.text((8, r * TH + 44), f"{g['長さ']:.1f}秒", font=fs, fill=(220, 220, 220))
        dr.text((8, r * TH + 66), f"{g['かたまり数']}かたまり", font=fs, fill=(220, 220, 220))
        for c, v in enumerate(g["代表"]):
            if not v.get("画像"): continue
            im = cv2.imdecode(np.fromfile(str(w.path(v["画像"])), np.uint8), cv2.IMREAD_COLOR)
            tile = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); tile.thumbnail((TW - 6, TH - 26))
            img.paste(tile, (L + c * TW + 3, r * TH + 24))
            mm, ss = divmod(v["t"], 60)
            dr.text((L + c * TW + 3, r * TH + 3), f"{int(mm)}:{ss:04.1f} 重{v['重なり']:.2f}", font=fs, fill=(200, 200, 200))
    path.parent.mkdir(exist_ok=True); img.save(path)
    return path


# ---------------------------------------------------------------- 2. 答えを使う
def view_picks(P, items, sim, alone, min_frac=0.02, min_count=5):
    """映り方ごとに少なくとも1つ（2026-12-05 A5）。大きさ・向き・姿勢のそれぞれの分け目について、その人のコマに
    min_count 個以上（かつ min_frac 以上）ある分け目で、まだ選んだ見本に無いものを、重ならない・端で切れていないコマから1つずつ選ぶ。
    点は (平均との似ている度合い ＋ その分け目の平均との似ている度合い) / 2。まだ無いほかの分け目も同時に満たすコマを優先する。
    分け目の平均と比べるのは、奥に小さく映るコマは全体の平均（手前で大きく映るコマが多い）から遠くなるため。
    返すのは [(k, j, 理由)]"""
    sc = {it: float(s) for it, s in zip(items, sim)}
    V = {it: P.view(*it) for it in items}
    F = {it: P.feat[it] for it in items}
    good = [it for it in items if not P.edge(*it) and P.crowd(*it) < alone]
    if not good: return []
    need = []
    for ax in VIEW_AXES:
        vals = [V[it][ax] for it in items if V[it][ax] is not None]
        for v in sorted(set(vals)):
            c = vals.count(v)
            if c >= max(min_count, min_frac * len(items)) and any(V[it][ax] == v for it in good): need.append((ax, v))
    cmean = {}
    for ax, v in need:
        X = np.stack([F[it] for it in items if V[it][ax] == v]); m = X.mean(0); cmean[(ax, v)] = m / (np.linalg.norm(m) + 1e-9)
    chosen, have = [], set()
    # 少ない分け目から先に（多い分け目は、ほかの分け目の見本で満たされやすい）
    need.sort(key=lambda av: sum(1 for it in good if V[it][av[0]] == av[1]))
    for ax, v in need:
        if (ax, v) in have: continue
        best, bv = None, -1e9
        for it in good:
            if V[it][ax] != v or it in chosen: continue
            q = (sc[it] + float(F[it] @ cmean[(ax, v)])) / 2
            q += 0.02 * sum(1 for a2 in VIEW_AXES if (a2, V[it][a2]) in cmean and (a2, V[it][a2]) not in have)
            if q > bv: best, bv = it, q
        if best is None: continue
        chosen.append(best)
        for a2 in VIEW_AXES:
            if V[best][a2] is not None: have.add((a2, V[best][a2]))
    return [(k, j, "映り方: " + "・".join(str(V[(k, j)][a2]) for a2 in VIEW_AXES)) for k, j in chosen]


def pick_samples(P, items, n, top, alone, views="なし"):
    """見本を n 個: 見た目が平均に近い上位 top から、重ならない・大きい・端で切れていないものを、時間を n 等分して選ぶ。
    views（2026-12-05 A5）: 「なし」はこれまでどおり。「含める」は先に映り方ごとに少なくとも1つ選び（view_picks）、残りを時間で選ぶ（合計 n）。
    「足す」は時間で n 個選んだうえに、まだ無い映り方の見本を足す（合計は n より多くなる）"""
    items, sim, _ = P.score_table(items)
    if not items: return []
    sc = {it: float(s) for it, s in zip(items, sim)}
    vp = view_picks(P, items, sim, alone) if views != "なし" else []
    if views == "含める": vp = vp[:n]
    nt = n - len(vp) if views == "含める" else n
    pre = [(k, j) for k, j, _ in vp]
    order = np.argsort(-sim)
    core = [items[i] for i in order[:max(n * 3, int(len(items) * top))]]
    cr = {it: P.crowd(*it) for it in set(core) | set(pre)}
    ok = [it for it in core if cr[it] < alone and not P.edge(*it)]
    for lim in (0.05, 0.1, 1.01):   # 足りなければ条件をゆるめる
        if len(ok) >= n: break
        ok = [it for it in core if cr[it] < lim]
    ok.sort(key=lambda it: P.t[it[0]])
    hmax = max(1.0, max(P.box[k, j, 3] - P.box[k, j, 1] for k, j in ok)) if ok else 1.0
    chosen, poses = [], []
    if views == "含める":
        chosen = list(pre); poses = [P.pose(k, j) for k, j in pre]
        ok = [it for it in ok if it not in pre]
    for part in (np.array_split(np.arange(len(ok)), min(nt, len(ok))) if nt > 0 and ok else []):
        best, bv = None, -1e9
        for i in part:
            k, j = ok[i]
            v = sc[(k, j)] + 0.3 * (P.box[k, j, 3] - P.box[k, j, 1]) / hmax - 2.0 * cr[(k, j)]
            if poses:
                v += 0.15 * min(float(np.linalg.norm(P.pose(k, j) - p)) for p in poses)   # 姿勢を散らす
            if v > bv: best, bv = (k, j), v
        k, j = best; chosen.append(best); poses.append(P.pose(k, j))
    if views == "足す":
        have = {tuple((a2, P.view(k, j)[a2]) for a2 in VIEW_AXES) for k, j in chosen}
        have = {x for h_ in have for x in h_}
        for k, j, _ in vp:   # 時間で選んだ見本にまだ無い映り方だけ足す
            vv = P.view(k, j)
            if (k, j) not in chosen and any((a2, vv[a2]) not in have for a2 in VIEW_AXES if vv[a2] is not None):
                chosen.append((k, j)); have |= {(a2, vv[a2]) for a2 in VIEW_AXES if vv[a2] is not None}
    why = {(k, j): r for k, j, r in vp}
    out = []
    for k, j in sorted(chosen, key=lambda it: P.t[it[0]]):
        e = {"t": round(float(P.t[k]), 3), "k": int(k), "j": int(j), "box": [round(float(v), 1) for v in P.box[k, j]],
             "似ている度合い": round(sc[(k, j)], 3), "重なり": round(cr.get((k, j), P.crowd(k, j)), 3)}
        if views != "なし":
            e["映り方"] = P.view(k, j); e["選んだ理由"] = why.get((k, j), "時間を散らす")
        out.append(e)
    return out


def group_time(P, gid):
    """仲間の時刻（記録を仲間ごとに分けるため。最初のコマの秒）"""
    m = P.members([gid])
    return round(float(P.t[m[0][0]]), 2) if m else None


def group_image(w, gid):
    """改善の記録に付ける画像（候補の1枚目）。無ければ False"""
    import cv2
    p = w.path(f"{IMG_DIR}/仲間{gid:02d}_1.jpg")
    if not p.exists(): return False
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    return im if im is not None else False


def apply_answer(w, a, quiet=False):
    P = People(w)
    if not w.path(ANSWER).exists(): raise FileNotFoundError(f"{ANSWER} がありません（register.html で名前を付けて保存してください）")
    ans = json.load(open(w.path(ANSWER)))
    names = [list(x) for x in ans.get("名前", [])]
    known = [x[0] for x in names]
    odd = []

    def prog(*args, **kw):
        if not quiet:
            w.progress(*args, **kw)

    def rec(種類, once=True, **kw):
        """once: 同じ段階・種類・名前・時刻の記録がすでにあれば書かない（やり直しても増やさない）"""
        odd.append({"種類": 種類, **{k: v for k, v in kw.items() if k in ("名前", "時刻", "メモ", "値")}})
        record(w, STAGE, 種類, 分類="おかしな所", once=once, **kw)

    by_name = {n: [] for n in known}; unknown_groups, not_person = [], []
    for gs, v in ans.get("仲間", {}).items():
        gid = int(gs)
        if gid not in P.group: rec("仲間.json に無い仲間", once=False, メモ=f"仲間 {gid}", 画像=False); continue
        if isinstance(v, list):   # あり得ない: 1つの仲間に2つの名前
            vs = [x for x in v if x not in SPECIAL]
            if len(set(vs)) > 1:
                rec("1つの仲間に2つの名前", 時刻=group_time(P, gid), メモ=f"仲間 {gid}: {', '.join(vs)}（名前を付けずに扱う）", 画像=group_image(w, gid))
                unknown_groups.append(gid); continue
            v = vs[0] if vs else (v[0] if v else "分からない")
        if v == "人ではない": not_person.append(gid); continue
        if v == "分からない" or not v: unknown_groups.append(gid); continue
        if v not in by_name:
            rec("名前の一覧に無い名前", 名前=v, メモ=f"仲間 {gid}（名前の一覧に足して使う）", 画像=False)
            names.append([v, ""]); known.append(v); by_name[v] = []
        by_name[v].append(gid)

    # かたまり単位の上書き（登録の答え.json の "かたまり" を正とし、未指定なら既存の 登録.json から引き継ぐ）
    raw_track_ans = ans.get("かたまり")
    if raw_track_ans is None and w.path("登録.json").exists():
        try:
            raw_track_ans = json.load(open(w.path("登録.json"))).get("かたまり")
        except Exception:
            raw_track_ans = None
    track_override = {}
    for ts, v in (raw_track_ans or {}).items():
        try:
            tid = int(ts)
        except (TypeError, ValueError):
            continue
        if not v or tid not in P.track:
            continue
        v = str(v)
        track_override[tid] = v
        if v not in SPECIAL and v not in by_name:
            rec("名前の一覧に無い名前", 名前=v, メモ=f"かたまり {tid}（名前の一覧に足して使う）", 画像=False)
            names.append([v, ""]); known.append(v); by_name[v] = []

    track_to_group = {}
    for g in P.groups:
        gid = int(g["番号"])
        for c in g.get("かたまり", []):
            track_to_group[int(c)] = gid

    answered = {int(x) for x in ans.get("仲間", {})}
    unanswered = [int(g["番号"]) for g in P.groups if int(g["番号"]) not in answered]
    prog(JOB, 10, "名前ごとにまとめている")

    # 名前ごとのかたまり・(k, j) を集計（仲間単位の割り当てより、かたまり単位の上書きを優先）
    name_items = {}
    for n in list(by_name.keys()):
        tr_list = []
        seen_t = set()
        for g in by_name[n]:
            for c in P.group[g].get("かたまり", []):
                cid = int(c)
                ov = track_override.get(cid)
                if ov is not None and ov != n:
                    continue
                if cid not in seen_t:
                    seen_t.add(cid)
                    tr_list.append((g, cid))
        for cid, ov in track_override.items():
            if ov == n and cid not in seen_t:
                seen_t.add(cid)
                tr_list.append((track_to_group.get(cid, -cid), cid))
        s = set()
        for _, cid in tr_list:
            s.update(P.track.get(cid, []))
        name_items[n] = (tr_list, sorted(s))

    used = [x for x in names if name_items.get(x[0], ([], []))[1]]
    for n in known:
        if not name_items.get(n, ([], []))[1]: rec("仲間が無い名前", 名前=n, メモ="名前の一覧にあるが、どの仲間にも付いていない（追う人に入れない）", 画像=False)
    length = float(w.settings.get("長さ") or (float(P.t[-1]) if len(P.t) else 0))
    total = {}
    for n, gids in by_name.items():
        tr_list, items = name_items[n]
        if not items: continue
        frames = {}
        for g, cid in tr_list:
            for k, j in P.track.get(cid, []): frames.setdefault(k, set()).add(g)
        both = sorted(k for k, s in frames.items() if len(s) > 1)
        if len(both) >= a.clash:
            gl = sorted({g for k in both for g in frames[k]})
            rec("同じ名前の仲間が同じ時刻にいる", 名前=n, 時刻=round(float(P.t[both[0]]), 2), 画像=False,
                メモ=f"仲間 {gl} が {len(both)}コマ（{len(both) * P.dt:.1f}秒）同時にいる。どれかは別の人", 値={"仲間": gl, "コマ数": len(both)})
        total[n] = len(frames) * P.dt
        if length and total[n] < a.short_ratio * length:
            rec("名前の長さの合計が短い", 名前=n, 画像=False,
                メモ=f"{total[n]:.1f}秒（動画 {length:.0f}秒の {100 * total[n] / length:.0f}%）。仲間の付け忘れか、見つけにくい人",
                値={"秒": round(total[n], 1), "動画の秒": length})
    for gid in unknown_groups + unanswered:
        L = float(P.group[gid].get("合計の長さ", 0))
        if L >= a.long_unnamed:
            rec("名前が付かなかった長い仲間", 時刻=group_time(P, gid), 画像=group_image(w, gid),
                メモ=f"仲間 {gid}（{L:.1f}秒、{'分からない' if gid in unknown_groups else '答えなし'}）", 値={"仲間": gid, "秒": L})

    # スコープ2（2026-12-08）: 人が足りないかもしれない — 多くのコマで、付けた名前の数より多くの人が映っている
    if P.n.size:
        many = int(np.percentile(P.n, 90))
        if many > len(used):
            rec("人が足りないかもしれない", 画像=False, メモ=f"名前は {len(used)} 人だが、1 割のコマで {many} 人以上映っている。仲間の付け忘れ・名前の足し忘れか、映り込んだ別の人",
                値={"名前の数": len(used), "コマの人数（上位1割）": many})
    w.settings["名前"] = used; w.settings["絵文字"] = ans.get("絵文字を使う", True) is not False; w.save()  # 2026-12-09: 絵文字なしは図に頭文字
    w._write("登録.json", {"説明": "名前ごとの仲間の番号（register_people.py --apply）。並びは設定.json の名前（図の d1〜）と同じ",
                           "名前": {n: by_name[n] for n, _ in used},
                           "かたまり": {str(tid): v for tid, v in sorted(track_override.items())},
                           "分からない": sorted(unknown_groups), "人ではない": sorted(not_person),
                           "答えなし": unanswered, "長さ": {n: round(total[n], 1) for n, _ in used},
                           "知らせ": [dict(x, 直し方=FIX.get(x["種類"], "「おかしい」で知らせてください")) for x in odd]})
    samples = {}
    for i, (n, _) in enumerate(used):
        prog(JOB, 15 + 80 * i / max(1, len(used)), f"見本を選んでいる: {n}")
        samples[n] = pick_samples(P, name_items[n][1], a.n, a.top, a.alone, a.views)
    w._write("見本.json", {"説明": f"1人あたり {a.n}個までの見本（register_people.py --apply）。t は秒、(k, j) は 人.npz のコマとその中の番号、box は体の枠",
                         "見本": samples})
    return used, by_name, unknown_groups, not_person, unanswered, samples, odd


# ---------------------------------------------------------------- 入口
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--apply", action="store_true", help="登録の答え.json から 名前・登録.json・見本.json を作る")
    ap.add_argument("--min-len", type=float, default=1.0, help="これより短い仲間（秒）は「短い」として扱う")
    ap.add_argument("--short", choices=("後ろ", "省く"), default="後ろ", help="短い仲間を候補の後ろに並べるか、省くか")
    ap.add_argument("--n", type=int, default=9, help="1人あたりの見本の数")
    ap.add_argument("--top", type=float, default=0.4, help="見本は見た目が平均に近い上位のこの割合から選ぶ")
    ap.add_argument("--alone", type=float, default=0.01, help="ほかの人の枠が自分の枠のこの割合以上に重なるコマは見本にしない（足りなければゆるめる）")
    ap.add_argument("--views", choices=("なし", "含める", "足す"), default="なし",
                    help="見本の映り方（大きさ・向き・姿勢）ごとに少なくとも1つ入れる（2026-12-05 A5）。含める=合計 --n の中で、足す=--n 個に足す、なし=入れない")
    ap.add_argument("--short-ratio", type=float, default=0.3, help="名前の長さの合計が動画のこの割合未満なら記録")
    ap.add_argument("--long-unnamed", type=float, default=10.0, help="名前が付かなかった仲間がこの秒数以上なら記録")
    ap.add_argument("--clash", type=int, default=3, help="同じ名前の仲間がこのコマ数以上同時にいたら記録")
    a = ap.parse_args()
    w = Work(a.work)
    T0 = time.time()
    try:
        w.progress(JOB, 0, "始める")
        if not a.apply:
            with w.timer(STAGE, 装置="CPU", 段="候補") as tm:
                cand, nshort = make_candidates(w, a)
                tm["仲間"] = len(cand["仲間"])
            w.progress(JOB, 100, f"候補ができた: 仲間 {len(cand['仲間'])}（短い {nshort}・{a.short}）", done=True)
            print(json.dumps({"仲間": len(cand["仲間"]), "短い仲間": nshort, "扱い": a.short, "確認の画像": str(w.path("確認") / "登録_一覧.png"),
                              "秒数": round(time.time() - T0, 1)}, ensure_ascii=False))
        else:
            with w.timer(STAGE, 装置="CPU", 段="答えを使う") as tm:
                used, by_name, unk, notp, unans, samples, odd = apply_answer(w, a)
                tm["人数"] = len(used)
            w.stage_done(STAGE, 人数=len(used), 仲間=sum(len(v) for v in by_name.values()), 分からない=len(unk), 人ではない=len(notp),
                         答えなし=len(unans), おかしな所=len(odd), 秒数=round(time.time() - T0, 1))
            w.progress(JOB, 100, f"できた: {len(used)}人・見本 {sum(len(v) for v in samples.values())}個・おかしな所 {len(odd)}", done=True)
            print(json.dumps({"人数": len(used), "名前": {n: by_name[n] for n, _ in used}, "分からない": unk, "人ではない": notp,
                              "答えなし": unans, "見本": {n: len(v) for n, v in samples.items()}, "おかしな所": odd}, ensure_ascii=False))
    except Exception as e:
        w.progress(JOB, 0, "失敗", error=f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
