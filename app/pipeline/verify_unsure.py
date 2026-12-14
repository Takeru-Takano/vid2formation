#!/usr/bin/env python3
"""製品の段階5.5「自信が持てない所の確認」（2026-12-05）。段階5（全員を追う）で回した結果のうち、自信が持てない所だけを
利用者に写真で確かめてもらう（使用者: 5 で回してみて、自信が持てない所を 5.5 でもう一度確かめる）。

  python pipeline/verify_unsure.py --work sample_song             # 候補 → verify.html?work=sample_song&kind=自信が持てない
  python pipeline/verify_unsure.py --work sample_song --apply     # 答えを 確定.json と 決め直す.json に
  試し（今の13人の結果から）:
  python pipeline/verify_unsure.py --work sample_song --from-dir app/一人を追う_結果 --suffix _まとめて決める.json

自信が持てない所（「自信の低さ」0〜1.5 の点を付け、高い順に全員で --n 枚まで。同じ人の 1秒以内は1枚に）:
  （種類ごとの上限 CAPS: ぶつかり 12・競り 12・SAMURAI 4・隠れている 9・画面の外 4 枚。足りなければ点の順に足す）
  ぶつかり   2人の枠が同じ人（IoU ≥ 0.5）。ぶつかり.json で直らなかったものは +0.5。2人それぞれの写真
  競り       13人の見本で、自分 − ほかでいちばん高い が 0.05 未満の区間（まとめて決める.py と同じ: 見分けAI ＋ 髪 × 0.5）
  隠れている 長く（--hide-min 秒以上）隠れている区間の 前・真ん中・後
  画面の外   画面の外になる前・戻った所
  SAMURAI    SAMURAI の枠が本番の枠に収まっていない（{名前}_SAMURAI_隠れ.json があれば）
出力: 自信が持てない所の候補.json（同じ人かの確認の候補.json と同じ形。種類 "自信が持てない"）・確認/自信が持てない/<名前>_<id>.jpg
      確認/自信が持てない_一覧.png（目で見る用）
--apply: 自信が持てない所の確認の答え.json → 確定.json（元 "5.5"。「隠れている」は 隠れている へ）・決め直す.json・改善の記録（利用者の直し）
試し: --tag _試し5.5（出力の名前に付ける。本物の 確定.json・決め直す.json は書かない。記録もしない）
"""
import argparse, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from verify_utils import (Work, TOOLS, People, Samples, SURE, tagged, resolve, load_json, write_json, emoji_of,  # noqa: E402
                      save_photo, add_confirmed, fmt_t, iou, samples_kj, timer)

STAGE = "5.5 自信が持てない所の確認"; JOB = "自信が持てない所の確認"
CAND = "自信が持てない所の候補.json"; ANSWER = "自信が持てない所の確認の答え.json"


def runs(mask, gap=2):
    """True の続く区間 [(a, b)]（b は含む）。gap コマまでの切れ目はつなぐ"""
    idx = np.where(mask)[0]; out = []
    for i in idx:
        if out and i - out[-1][1] <= gap + 1: out[-1][1] = i
        else: out.append([i, i])
    return [(a, b) for a, b in out]


class Track:
    def __init__(self, name, d, P):
        self.name = name; self.t = np.array(d["t"], float); self.box = d["box"]; self.state = d["state"]
        T = len(self.t); self.k = np.full(T, -1); self.j = [None] * T
        self.vis = np.array([s == "見えている" and b is not None for s, b in zip(self.state, self.box)])
        self.hid = np.array([s == "隠れている" for s in self.state])
        self.out = np.array([s.startswith("画面の外") for s in self.state])
        for i in range(T):
            k = P.k_of(self.t[i])
            if abs(P.t[k] - self.t[i]) > 0.05: continue
            self.k[i] = k
            if self.vis[i]: self.j[i] = P.j_of(k, self.box[i])
        self.dt = float(np.median(np.diff(self.t))) if T > 1 else 0.083


def nearest(T, x):
    i = np.clip(np.searchsorted(T, x), 1, len(T) - 1) if len(T) > 1 else np.zeros(len(x), int)
    if len(T) > 1: i = np.where(np.abs(T[i - 1] - x) <= np.abs(T[i] - x), i - 1, i)
    return i


def photo(tr, i, kind, why, score, **extra):
    return {"名前": tr.name, "i": int(i), "t": float(tr.t[i]), "種類": kind, "理由": why, "自信の低さ": float(score), **extra}


def find(trs, S, P, a, broken):
    """候補のまとまり [{点, 写真: [...]}]（ぶつかりは2人の写真で1つのまとまり）"""
    groups = []
    names = [tr.name for tr in trs]
    # 1. ぶつかり（2人の枠が同じ人）
    for x in range(len(trs)):
        for y in range(x + 1, len(trs)):
            A, B = trs[x], trs[y]
            if not len(A.t) or not len(B.t): continue
            idxB = nearest(B.t, A.t)   # A の各時刻に いちばん近い B の番号
            same = np.zeros(len(A.t), bool)
            for i in range(len(A.t)):
                ib = idxB[i]
                if A.vis[i] and B.vis[ib] and abs(B.t[ib] - A.t[i]) < 0.05 and iou(A.box[i], B.box[ib]) >= 0.5: same[i] = True
            for r0, r1 in runs(same, gap=2):
                L = (r1 - r0 + 1) * A.dt; m = (r0 + r1) // 2
                t0, t1 = float(A.t[r0]), float(A.t[r1])
                fixed_not = any(set(b["2人"]) == {A.name, B.name} and b["t0"] <= t1 + 0.2 and b["t1"] >= t0 - 0.2 for b in broken)
                sc = 0.7 + 0.3 * min(1.0, L / 1.5) + (0.5 if fixed_not else 0.0)
                why = f"ぶつかり（{{}}と同じ人に付いている {fmt_t(t0)}〜{fmt_t(t1)}）" + ("・直らなかった" if fixed_not else "")
                groups.append({"点": sc, "写真": [photo(A, m, "ぶつかり", why.format(B.name), sc, 相手=B.name),
                                                photo(B, idxB[m], "ぶつかり", why.format(A.name), sc, 相手=A.name)]})
    for tr in trs:
        # 2. 競り
        mg = np.full(len(tr.t), np.nan); other = [None] * len(tr.t)
        for i in range(len(tr.t)):
            if tr.j[i] is None: continue
            m, o = S.margin(int(tr.k[i]), tr.j[i], tr.name) if tr.name in S.names else (None, None)
            if m is not None: mg[i] = m; other[i] = o
        for r0, r1 in runs(np.nan_to_num(mg, nan=9) < SURE, gap=2):
            seg = mg[r0:r1 + 1]; i = r0 + int(np.nanargmin(seg)); mmin = float(mg[i]); L = (r1 - r0 + 1) * tr.dt
            if L < a.min_len and mmin > -0.05: continue
            sc = float(np.clip((SURE - mmin) / 0.25, 0, 1)) * (0.6 + 0.4 * min(1.0, L / 1.0))
            groups.append({"点": sc, "写真": [photo(tr, i, "競り", f"競りが小さい（{other[i]}に近い、{mmin:+.2f}・{L:.1f}秒）", sc, 相手=other[i],
                                                 競り=round(mmin, 3))]})
        # 3. 長く隠れている（前・真ん中・後）
        for r0, r1 in runs(tr.hid, gap=0):
            L = (r1 - r0 + 1) * tr.dt
            if L < a.hide_min: continue
            sc = 0.35 + 0.35 * min(1.0, L / 6.0); ps = []
            if r0 > 0 and tr.vis[r0 - 1]: ps.append(photo(tr, r0 - 1, "隠れている", f"隠れる前（{L:.1f}秒 隠れている）", sc))
            ps.append(photo(tr, (r0 + r1) // 2, "隠れている", f"隠れている真ん中（{L:.1f}秒）", sc))
            if r1 + 1 < len(tr.t) and tr.vis[r1 + 1]: ps.append(photo(tr, r1 + 1, "隠れている", f"隠れたあと出てきた所（{L:.1f}秒 隠れていた）", sc))
            groups.append({"点": sc, "写真": ps})
        # 4. 画面の外の前後
        for r0, r1 in runs(tr.out, gap=0):
            L = (r1 - r0 + 1) * tr.dt; sc = 0.35 + (0.25 if L < 1.5 else 0.0)
            if r0 > 0 and tr.vis[r0 - 1]:
                groups.append({"点": sc, "写真": [photo(tr, r0 - 1, "画面の外", f"画面の外になる前（{L:.1f}秒 外）", sc)]})
            if r1 + 1 < len(tr.t) and tr.vis[r1 + 1]:
                groups.append({"点": sc, "写真": [photo(tr, r1 + 1, "画面の外", f"画面の外から戻った所（{L:.1f}秒 外）", sc)]})
        # 5. SAMURAI と本番の食い違い
        if tr.sam is not None:
            ST, SB = tr.sam
            frac = np.full(len(tr.t), np.nan); sb_at = [None] * len(tr.t)
            for i in range(len(tr.t)):
                if tr.box[i] is None: continue
                q = int(np.argmin(np.abs(ST - tr.t[i])))
                if abs(ST[q] - tr.t[i]) > 0.05 or not SB[q]: continue
                s, b = SB[q], tr.box[i]
                iw = min(s[2], b[2]) - max(s[0], b[0]); ih = min(s[3], b[3]) - max(s[1], b[1])
                ar = max(1.0, (s[2] - s[0]) * (s[3] - s[1]))
                frac[i] = max(0.0, iw) * max(0.0, ih) / ar; sb_at[i] = s
            for r0, r1 in runs(np.nan_to_num(frac, nan=1) < 0.5, gap=2):
                L = (r1 - r0 + 1) * tr.dt
                if L < a.min_len: continue
                i = r0 + int(np.nanargmin(frac[r0:r1 + 1])); f = float(frac[i])
                sc = 0.4 + 0.4 * min(1.0, L / 1.0) * (1 - f)
                groups.append({"点": sc, "写真": [photo(tr, i, "SAMURAI", f"SAMURAI の枠が本番の枠に収まっていない（{100 * f:.0f}%・{L:.1f}秒）", sc,
                                                     SAMURAIの枠=[round(float(v), 1) for v in sb_at[i]])]})
    return groups


def retro_cases(trs, P, cap):
    """長い隠れ・画面外区間と前後の確かな候補を5.5で見比べる材料にする。"""
    out = []
    for tr in trs:
        valid = np.array([tr.vis[i] and tr.j[i] is not None for i in range(len(tr.t))])
        for mask, state in ((tr.hid, "隠れている"), (tr.out, "画面の外")):
            for r0, r1 in runs(mask, gap=0):
                if (r1-r0+1)*tr.dt < 0.7: continue
                left = np.where(valid[:r0])[0]
                right = np.where(valid[r1+1:])[0] + r1 + 1
                if not len(left) or not len(right): continue
                li, ri = int(left[-1]), int(right[0])
                if tr.t[ri]-tr.t[li] > 24: continue
                t0, t1 = float(tr.t[r0]), float(tr.t[r1])
                prediction = None
                if state == "隠れている":
                    # 隠れた区間の中央にあるAI推定枠を、前後の確かな候補と並べて確認する。
                    pi = (r0 + r1) // 2
                    if tr.box[pi] is not None and tr.k[pi] >= 0:
                        prediction = {"t":round(float(tr.t[pi]),3), "k":int(tr.k[pi]),
                                      "box":[round(float(v),1) for v in tr.box[pi]]}
                # 画面外でも短時間に到達できない区間は独立して確認対象にする。
                c = {"id": f"retro{len(out)+1:03d}", "名前":tr.name, "種類":"遡り確認", "状態":state,
                     "t0":round(t0,3), "t1":round(t1,3), "前": {"t":round(float(tr.t[li]),3), "j":int(tr.j[li]), "k":int(tr.k[li]), "box":tr.box[li]},
                     "後": {"t":round(float(tr.t[ri]),3), "j":int(tr.j[ri]), "k":int(tr.k[ri]), "box":tr.box[ri]},
                     "理由":f"{state}区間の前後を比較。後の候補が予想した位置と違うなら、最後の確かな点まで訂正できます。"}
                if prediction: c["AIの予測"] = prediction
                c["再出現候補"] = [{"j":j, "box":[round(float(v),1) for v in P.box[tr.k[ri],j]]}
                                     for j in range(int(P.n[tr.k[ri]])) if not np.isnan(P.box[tr.k[ri],j]).any()]
                out.append(c)
                if len(out) >= cap: return out
    return out


def collision_intervals(data):
    """ぶつかり記録の現行グループ形式と旧イベント形式を、区間一覧へそろえる。"""
    if isinstance(data, dict):
        groups = data.get("まとまり（直らなかった）")
        if not isinstance(groups, list) or not groups:
            groups = data.get("直らなかった", [])
    elif isinstance(data, list):
        groups = data
    else:
        groups = []
    out = []
    for item in groups:
        if not isinstance(item, dict) or not isinstance(item.get("2人"), (list, tuple)):
            continue
        t0, t1 = item.get("t0", item.get("t")), item.get("t1", item.get("t"))
        try:
            t0, t1 = float(t0), float(t1)
        except (TypeError, ValueError):
            continue
        out.append({**item, "t0": t0, "t1": t1})
    return out


# 種類ごとの上限（競りの区間がいちばん多く出るので、ほかの種類も見られるように。足りなければ点の順に上限なしで足す）
CAPS = {"ぶつかり": 12, "競り": 12, "SAMURAI": 4, "隠れている": 9, "画面の外": 4}


def choose(groups, n, per_name, gap=1.0):
    groups = sorted(groups, key=lambda g: -g["点"])
    out = []; cnt = Counter(); kinds = Counter(); taken = set()
    for capped in (True, False):
        for gi, g in enumerate(groups):
            if len(out) >= n: break
            if gi in taken: continue
            kind = g["写真"][0]["種類"]
            if capped and kinds[kind] + len(g["写真"]) > CAPS.get(kind, 99): continue
            add = []
            for p in g["写真"]:
                if cnt[p["名前"]] >= per_name: continue
                if any(o["名前"] == p["名前"] and abs(o["t"] - p["t"]) < gap for o in out + add): continue
                add.append(p)
            if not add: continue
            taken.add(gi); out += add; kinds[kind] += len(add)
            for p in add: cnt[p["名前"]] += 1
    return out


def overview(w, people, path, cols=8):
    """確認の画像（目で見る用）: 写真を時刻順に並べ、名前・理由を書く"""
    import cv2
    from PIL import Image, ImageDraw
    from common import font
    L = sorted([(c, n) for n, cs in people.items() for c in cs], key=lambda x: x[0]["t"])
    if not L: return None
    TW, TH = 230, 380; rows = (len(L) + cols - 1) // cols
    img = Image.new("RGB", (TW * cols, TH * rows), (20, 20, 20)); dr = ImageDraw.Draw(img); f, fs = font(18), font(13)
    for x, (c, n) in enumerate(L):
        ox, oy = (x % cols) * TW, (x // cols) * TH
        im = cv2.imdecode(np.fromfile(str(w.dir / c["画像"]), np.uint8), cv2.IMREAD_COLOR)
        if im is not None:
            tile = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)); tile.thumbnail((TW - 6, TH - 96)); img.paste(tile, (ox + 3, oy + 94))
        dr.text((ox + 4, oy + 2), f"{x + 1} {fmt_t(c['t'])}  {c['自信の低さ']:.2f}", font=f, fill=(255, 255, 0))
        dr.text((ox + 4, oy + 24), f"{n}（{c['状態']}）", font=f, fill=(120, 255, 120))
        why = c["理由"]
        for li in range(3):
            dr.text((ox + 4, oy + 48 + 15 * li), why[li * 17:(li + 1) * 17], font=fs, fill=(255, 190, 120))
    path.parent.mkdir(exist_ok=True); img.save(path)
    return path


def make(w, a, tag, progress):
    import cv2
    src = resolve(a.from_dir) if a.from_dir else w.dir
    files = sorted(Path(src).glob("*" + a.suffix))
    order = [n for n, _ in (w.names() or [])]
    trs_json = {f.name[:-len(a.suffix)]: f for f in files if not f.name.startswith("_") and not f.name.startswith("全員")}
    names = [n for n in order if n in trs_json] + sorted(n for n in trs_json if n not in order)
    if not names: sys.exit(f"追跡の結果がありません: {src}/*{a.suffix}（段階5 全員を追う を先に）")
    sp = w.path(a.samples) if a.samples else w.path("見本.json")
    if not sp.exists() and a.from_dir: sp = TOOLS / "一人を追う_結果" / "全員_見本.json"
    if not sp.exists(): sys.exit(f"見本がありません: {sp}")
    progress(3, "人.npz と見本を読んでいる")
    P = People(w); S = Samples(P, samples_kj(P, sp))
    trs = []
    for i, n in enumerate(names):
        progress(5 + 30 * i / len(names), f"{n} の結果を読んでいる")
        tr = Track(n, load_json(trs_json[n]), P); tr.sam = None
        sf = Path(src) / f"{n}{a.samurai_suffix}"
        if not sf.exists(): sf = Path(src) / "追跡の途中" / f"{n}{a.samurai_suffix}"  # track_all.py は 追跡の途中/ に書く
        if sf.exists():
            sj = load_json(sf); tr.sam = (np.array(sj["t"], float), sj["box"])
        trs.append(tr)
    cp = resolve(a.collisions) if a.collisions else w.path("ぶつかり.json")
    B = load_json(cp, None); broken = collision_intervals(B)
    progress(40, "自信が持てない所を探している")
    groups = find(trs, S, P, a, broken)
    pick = choose(groups, a.n, a.per_name)
    retros = retro_cases(trs, P, a.retro_n)
    print(f"候補のまとまり {len(groups)}（{dict(Counter(g['写真'][0]['種類'] for g in groups))}）→ 写真 {len(pick)}枚 "
          f"{dict(Counter(p['種類'] for p in pick))}", flush=True)
    sub = "自信が持てない" + tag; cap = cv2.VideoCapture(str(w.video())); em = emoji_of(w)
    by = {tr.name: tr for tr in trs}; people = {n: [] for n in names}
    for x, p in enumerate(sorted(pick, key=lambda p: (names.index(p["名前"]), p["t"]))):
        if x % 5 == 0: progress(50 + 45 * x / max(1, len(pick)), "写真を書いている")
        tr = by[p["名前"]]; i = p["i"]; k = int(tr.k[i]) if tr.k[i] >= 0 else P.k_of(tr.t[i]); j = tr.j[i]
        box = tr.box[i]
        L = people[p["名前"]]; cid = f"q{len(L) + 1:02d}"; rel = f"確認/{sub}/{p['名前']}_{cid}.jpg"
        others = []
        if p.get("相手") and p["種類"] == "ぶつかり":
            o = by[p["相手"]]; q = int(np.argmin(np.abs(o.t - tr.t[i])))
            if o.box[q] is not None: others.append(np.array(o.box[q], float))
        if p.get("SAMURAIの枠"): others.append(np.array(p["SAMURAIの枠"], float))
        if box is not None:
            save_photo(cap, P, k, box, w.dir / rel, color=(0, 220, 0) if tr.state[i] == "見えている" else (0, 200, 255), others=others,
                       include_others=bool(p.get("SAMURAIの枠")), j=None if j is None else int(j), dim_given=False)
        c = {"id": cid, "t": round(float(tr.t[i]), 3), "k": k, "j": None if j is None else int(j),
             "box": None if box is None else [round(float(v), 1) for v in box], "画像": rel if box is not None else None,
             "理由": p["理由"], "種類": p["種類"], "状態": tr.state[i], "自信の低さ": round(p["自信の低さ"], 3)}
        for key in ("相手", "競り", "SAMURAIの枠"):
            if key in p: c[key] = p[key]
        L.append(c)
    people = {n: L for n, L in people.items() if L}
    D = {"種類": "自信が持てない", "作品": w.song, "元": str(Path(src).resolve()) + "/*" + a.suffix,
         "名前の候補": [[n, em.get(n, "")] for n in names],
         "説明": "名前ごとに、段階5の結果で自信が持てない所の写真（緑の枠＝見えている、黄色の枠＝隠れていると決めた所の枠。灰色の枠＝相手や SAMURAI）。"
                 "違う写真に印を付けて、本当は誰か（隠れている を含む）を答える",
         "人": people, "遡り確認": retros}
    p = w.path(tagged(CAND, tag)); write_json(p, D)
    progress(96, "確認の画像を作っている")
    png = overview(w, people, w.path("確認") / tagged("自信が持てない_一覧.png", tag))
    return p, png, len(pick), Counter(c["種類"] for L in people.values() for c in L)


def apply(w, a, tag, progress):
    C = load_json(w.path(tagged(CAND, tag)))
    if not C: sys.exit("候補がありません（先に --work だけで候補を作る）")
    # 答えが無いまま --apply すると段階が済みになってしまうので止める（register_people.py と同じ扱い。2026-12-05 通し試し）
    if not w.path(tagged(ANSWER, tag)).exists(): raise FileNotFoundError(f"{tagged(ANSWER, tag)} がありません（verify.html で確かめて保存してください）")
    ans = load_json(w.path(tagged(ANSWER, tag)), {}) or {}
    names = [n for n, _ in C.get("名前の候補", [])] or list(C["人"])
    確定L, 違うL, 隠れL, wrong = [], [], [], []
    retroL = []
    retro_answers = ans.get("遡り訂正", {}) or {}
    難しいL = []
    again = set()
    for name, L in C["人"].items():
        A = ans.get(name)
        if A is None: continue   # 開いていない人は確かめていない（「合っている」にしない）
        for c in L:
            r = A.get(c["id"]) or {}
            ok = r.get("答え", "合っている") != "違う"; real = r.get("本当は") or "分からない"
            has = c.get("j") is not None
            e = {"t": c["t"], "k": c["k"], "j": c.get("j"), "元": "5.5"}
            mark = r.get("印")   # 2026-12-09: ほぼ隠れ・難しい（verify_same.py と同じ）
            if ok:
                if c.get("状態") == "隠れている" and mark != "ほぼ隠れ": 隠れL.append({"t": c["t"], "名前": name, "元": "5.5"})
                elif has:
                    確定L.append({**e, "名前": name, **({"印": mark} if mark else {})})
                    if mark == "難しい": 難しいL.append({**e, "名前": name, "box": c.get("box")})
                elif mark == "ほぼ隠れ": 隠れL.append({"t": c["t"], "名前": name, "元": "5.5"})
                continue
            wrong.append((name, c, real)); again.add(name)
            if has: 違うL.append({**e, "名前": name, "本当は": real})
            if real in names:
                again.add(real)
                if has: 確定L.append({**e, "名前": real})
            elif real == "隠れている": 隠れL.append({"t": c["t"], "名前": name, "元": "5.5"})
            if real in names and r.get("本人は後ろに隠れている"):  # 枠は前の人に取られ、本人はその後ろに隠れている
                隠れL.append({"t": c["t"], "名前": name, "元": "5.5", "前の人": real})
    for c in C.get("遡り確認", []):
        r = retro_answers.get(c["id"], {})
        state = r.get("状態")
        if state not in ("隠れている", "見失い", "画面の外"): continue
        re = r.get("再出現")
        if re and (not isinstance(re, dict) or re.get("t") is None or re.get("j") is None): re = None
        t0 = float(r.get("t0", c["t0"])); t1 = float(r.get("t1", c["t1"]))
        if t1 < t0: t0, t1 = t1, t0
        retroL.append({"名前":c["名前"], "t0":t0, "t1":t1, "状態":state,
                      **({"再出現":{"t":float(re["t"]), "j":int(re["j"])}} if re else {}),
                      "元":"5.5",
                      "理由":r.get("理由", "5.5で前後を確認")})
        again.add(c["名前"])
    pc = add_confirmed(w, tag, "5.5", 確定L, 隠れL, 違うL)
    if retroL:
        D = load_json(pc, {}) or {}
        old = D.get("遡り訂正", [])
        keys = {(x.get("名前"), round(float(x.get("t0", -1)),2), round(float(x.get("t1", -1)),2)) for x in retroL}
        D["遡り訂正"] = [x for x in old if (x.get("名前"), round(float(x.get("t0", -1)),2), round(float(x.get("t1", -1)),2)) not in keys] + retroL
        write_json(pc, D)
    # 今回更新した訂正に加え、以前から確定.jsonにある訂正も再追跡対象にする。
    confirmed = load_json(pc, {}) or {}
    for correction in confirmed.get("遡り訂正", []):
        n = correction.get("名前")
        if n: again.add(n)
    from verify_same import add_hard
    add_hard(w, tag, "5.5", 難しいL)
    order = [n for n in names if n in again]
    write_json(w.path(tagged("決め直す.json", tag)), {"説明": "5.5 自信が持てない所の確認 で違うと答えた人（と本当はその人だった人）。track_all.py --names で決め直す",
                                                   "名前": order})
    if not tag:
        from progress_log import record
        for name, c, real in wrong:
            record(w, STAGE, "自信が持てない所の直し", 分類="利用者の直し", 時刻=c["t"], 名前=name, 枠=c.get("box"),
                   AI=f"{name}（{c.get('状態')}）", 利用者=real,
                   値={"id": c["id"], "k": c["k"], "j": c.get("j"), "種類": c.get("種類"), "理由": c.get("理由"), "box": c.get("box")})
    return {"確かめた": sum(len(L) for n, L in C["人"].items() if n in ans), "違う": len(wrong), "遡り訂正":len(retroL), "決め直す": order, "確定": pc.name,
            "違う内訳": dict(Counter(c.get("種類") for _, c, _ in wrong))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--tag", default="", help="出力の名前に付ける印（試しは _試し5.5）")
    ap.add_argument("--from-dir", default=None, help="追跡の結果のフォルダ（既定は作品のフォルダ）")
    ap.add_argument("--suffix", default="_追跡.json", help="追跡の結果のファイルの名前の終わり")
    ap.add_argument("--samurai-suffix", default="_SAMURAI_隠れ.json", help="SAMURAI の結果（同じフォルダ）の名前の終わり")
    ap.add_argument("--samples", default=None, help="見本（作品のフォルダから。既定 見本.json。--from-dir で無ければ 一人を追う_結果/全員_見本.json）")
    ap.add_argument("--collisions", default=None, help="ぶつかり.json（既定は作品のフォルダ）")
    ap.add_argument("--n", type=int, default=40, help="全員で何枚まで")
    ap.add_argument("--retro-n", type=int, default=80, help="前後比較する隠れ・画面外区間の上限")
    ap.add_argument("--per-name", type=int, default=8, help="一人あたり何枚まで")
    ap.add_argument("--hide-min", type=float, default=1.5, help="この秒数以上隠れている区間を見せる")
    ap.add_argument("--min-len", type=float, default=0.25, help="競り・SAMURAI の区間の最短（秒）")
    a = ap.parse_args()
    w = Work(a.work); tag = a.tag
    quiet = bool(tag or a.from_dir)   # 試しは 処理.json・かかった時間.json に書かない

    def progress(pct, msg, **k):
        if quiet: print(f"[{JOB}{tag}] {pct:.0f}% {msg}", flush=True)
        else: w.progress(JOB, pct, msg, **k)

    T0 = time.time()
    try:
        progress(1, "答えを入れている" if a.apply else "自信が持てない所を探している")
        with timer(w, "試し" if quiet else "", STAGE, 装置="CPU", 段="答えを入れる" if a.apply else "候補") as tm:
            if a.apply:
                res = apply(w, a, tag, progress); tm.update({"違う": res["違う"]})
                msg = f"違う {res['違う']}枚。決め直す人: {'・'.join(res['決め直す']) or 'なし'}"
                if not tag:
                    w.stage_done(STAGE, 違う=res["違う"], 決め直す=res["決め直す"], 秒数=round(time.time() - T0, 1))
                print(res, flush=True)
            else:
                p, png, n, cnt = make(w, a, tag, progress); tm["写真"] = n
                msg = f"{n}枚の写真ができた（{'・'.join(f'{k} {v}' for k, v in cnt.items())}）"
                print(p, png, flush=True)
        progress(100, msg, done=True)
    except SystemExit as e:
        progress(0, str(e), error=str(e)); raise
    except Exception as e:
        progress(0, "エラー", error=repr(e)); raise


if __name__ == "__main__":
    main()
