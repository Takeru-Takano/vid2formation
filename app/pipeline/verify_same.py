#!/usr/bin/env python3
"""製品の段階3.5「同じ人かの確認」（2026-12-05）。追う前に、名前を付けた仲間が本当にその人か、利用者に写真で確かめてもらう
（使用者: 追う前の方がロスが少ない）。

  python pipeline/verify_same.py --work sample_song            # 候補を作る → verify.html?work=sample_song&kind=同じ人
  python pipeline/verify_same.py --work sample_song --apply    # 答えを 登録.json・見本.json・確定.json に入れる

候補: 登録.json（名前→仲間）・仲間.json・かたまり.json・人.npz から、一人ずつ 24枚ほど:
  同じ時刻に2人いるかたまり（最優先）＋ 時間を散らした 12枚（はっきり映っているコマ）＋ まだ写真の無い仲間から1枚ずつ
  ＋ 仲間の端（見た目が平均から遠い・ほかの名前の平均に近い・2人が重なっている。かたまりが重ならないように）
  → 確認/同じ人/<名前>_<id>.jpg、同じ人かの確認の候補.json
--apply: 同じ人かの確認の答え.json（答えにある人の、印を付けなかった写真は「合っている」。答えに無い人は確かめていない）から
  ・違う写真のかたまりを正しい人へ付け替える（確かめた写真が2枚以上あって全部同じ人に違うなら、仲間ごと付け替える）
    登録.json に {"かたまり": {"<かたまりの番号>": "<名前> か 分からない か 2人 か 隠れている"}} を足す（仲間の名前より優先）
  ・見本.json を作り直す（register_people.py の選び方で選び、確かめて合っていた写真を3つまで時刻の近いものと入れ替える）
  ・確定.json に 確定／違う／隠れている を元 "3.5" で入れる
  ・改善の記録に「利用者の直し」を、違うと言われた写真ごとに残す
試し: --registration 登録_試し3.5.json（か --tag _試し3.5。名前の _試し… が出力の印になる）。出力はみな その印付き（本物の 登録.json・見本.json・確定.json は書かない。記録もしない）。
試しの登録を作る: --make-test-registration（一人を追う_結果/全員_見本.json の時刻と枠に重なる仲間に名前を付ける → 登録_試し3.5.json）
  （登録_試し.json は register_people.py の試しが使うので、ここでは使わない）
"""
import argparse, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from verify_utils import (Work, TOOLS, People, Samples, tagged, load_json, write_json, emoji_of, save_photo,  # noqa: E402
                      add_confirmed, fmt_t, timer)

STAGE = "3.5 同じ人かの確認"; JOB = "同じ人かの確認"
OTHER = ("分からない", "2人", "隠れている")


class Reg:
    """登録（名前→仲間、かたまりごとの付け替え）から、名前ごとの (k, j, かたまり, 仲間) を出す"""
    def __init__(self, w, reg):
        self.reg = reg
        self.tracks = {tr["番号"]: tr for tr in load_json(w.path("かたまり.json"))["かたまり"]}
        self.groups = {g["番号"]: g for g in load_json(w.path("仲間.json"))["仲間"]}
        self.group_of = {tid: g["番号"] for g in self.groups.values() for tid in g["かたまり"]}

    def owner(self):
        """かたまりの番号 → 名前（か 分からない など）"""
        own = {}
        for name, gs in self.reg["名前"].items():
            for g in gs:
                for tid in self.groups[int(g)]["かたまり"]: own[tid] = name
        for tid, v in (self.reg.get("かたまり") or {}).items(): own[int(tid)] = v
        return own

    def rows(self, names):
        out = {n: [] for n in names}
        for tid, name in self.owner().items():
            if name not in out: continue
            for k, j in self.tracks[tid]["コマ"]: out[name].append((k, j, tid, self.group_of.get(tid)))
        for n in out: out[n].sort()
        return out


def centers(P, rows):
    c = {}
    for n, R in rows.items():
        F = np.array([P.fe[k, j] for k, j, _, _ in R if P.has[k, j]])
        c[n] = (F.mean(0) / (np.linalg.norm(F.mean(0)) + 1e-9)) if len(F) else None
    return c


def row_stats(P, R, name, cen):
    """各コマの: 自分の平均との似ている度合い・ほかの名前の平均でいちばん近い（度合いと名前）・重なり・高さ"""
    others = [(n, c) for n, c in cen.items() if n != name and c is not None]
    OC = np.array([c for _, c in others]) if others else np.zeros((0, P.fe.shape[-1]))
    st = []
    for k, j, tid, g in R:
        if not P.has[k, j] or cen[name] is None: continue
        f = P.fe[k, j]; own = float(f @ cen[name])
        if len(OC):
            o = OC @ f; a = int(o.argmax()); near, nn = float(o[a]), others[a][0]
        else: near, nn = -1.0, None
        b = P.box[k, j]
        st.append({"k": k, "j": j, "tid": tid, "g": g, "t": float(P.t[k]), "own": own, "near": near, "near_name": nn,
                   "ov": P.overlap(k, j), "h": float(b[3] - b[1]), "box": [round(float(v), 1) for v in b]})
    return st


def pick_candidates(st, n_spread, n_total, gap, rows=None):
    """同じ時刻に2人いるかたまり（最優先） → 時間を散らした n_spread 枚 → まだ写真の無い仲間から1枚ずつ → 端（遠い・ほかの人に近い・重なり）で n_total 枚まで"""
    if not st: return []
    out = []; used_tid = set()
    far_ok = lambda s: all(abs(s["t"] - o["t"]) >= gap for o in out)
    clear = lambda s: (s["ov"] > 0.02, -(s["own"] + 0.5 * s["h"] / 1000.0))
    # 同じコマ k に異なる tid が2つ以上ある（同時出現）かたまりを最優先で1枚ずつ入れる
    by_k = defaultdict(set)
    if rows is not None:
        for k, _, tid, _ in rows: by_k[k].add(tid)
    else:
        for s in st: by_k[s["k"]].add(s["tid"])
    dup_k = {k for k, tids in by_k.items() if len(tids) >= 2}
    if dup_k:
        dup_by_tid = defaultdict(list)
        for s in st:
            if s["k"] in dup_k: dup_by_tid[s["tid"]].append(s)
        dup_best = lambda s: (s["ov"] > 0.02, round(s["ov"], 2), -s["h"])
        dup_picks = sorted(((len(L), tid, min(L, key=dup_best)) for tid, L in dup_by_tid.items()),
                           key=lambda x: (-x[0], x[1]))
        max_dup = max(4, n_total // 3)
        for _, tid, s in dup_picks[:max_dup]:
            if tid in used_tid: continue
            out.append({**s, "理由": "同じ時刻に2人いる"}); used_tid.add(tid)
    t0, t1 = min(s["t"] for s in st), max(s["t"] for s in st)
    n_spread_eff = min(n_spread, max(4, n_total - len(out) - 4)) if len(out) < n_total else 0
    if n_spread_eff > 0:
        edges = np.linspace(t0, t1 + 1e-6, n_spread_eff + 1)
        for a, b in zip(edges[:-1], edges[1:]):
            c = sorted([s for s in st if a <= s["t"] < b and far_ok(s)], key=clear)
            if c: out.append({**c[0], "理由": "時間を散らした"}); used_tid.add(c[0]["tid"])
    have_g = {s["g"] for s in out}
    for g in sorted({s["g"] for s in st} - have_g, key=lambda x: (x is None, x)):
        c = sorted([s for s in st if s["g"] == g and far_ok(s)], key=clear)
        if c: out.append({**c[0], "理由": f"仲間 {g} の写真"}); used_tid.add(c[0]["tid"])
    kinds = [("見た目が平均から遠い", sorted(st, key=lambda s: s["own"])),
             ("ほかの人に近い", sorted(st, key=lambda s: s["own"] - s["near"])),
             ("2人が重なっている", sorted([s for s in st if s["ov"] >= 0.25], key=lambda s: -s["ov"]))]
    pos = [0] * len(kinds)
    while len(out) < n_total and any(p < len(L) for p, (_, L) in zip(pos, kinds)):
        for i, (why, L) in enumerate(kinds):
            if len(out) >= n_total: break
            while pos[i] < len(L):
                s = L[pos[i]]; pos[i] += 1
                if s["tid"] in used_tid or not far_ok(s): continue
                if why == "ほかの人に近い": why2 = f"{s['near_name']}に近い"
                else: why2 = why
                out.append({**s, "理由": why2}); used_tid.add(s["tid"]); break
    out.sort(key=lambda s: s["t"])
    return out


def make(w, a, tag, reg_path, progress):
    import cv2
    reg = load_json(reg_path)
    if not reg: sys.exit(f"登録がありません: {reg_path}（段階3 人の登録 を先に）")
    names = list(reg["名前"])
    P = People(w); R = Reg(w, reg); rows = R.rows(names); cen = centers(P, rows)
    em = emoji_of(w)
    sub = "同じ人" + tag; out_dir = w.path("確認") / sub
    cap = cv2.VideoCapture(str(w.video()))
    people = {}; n_all = 0
    for ni, name in enumerate(names):
        progress(5 + 90 * ni / max(1, len(names)), f"{name} の写真を選んでいる")
        st = row_stats(P, rows[name], name, cen)
        cands = pick_candidates(st, a.spread, a.n, a.gap, rows=rows[name])
        L = []
        for i, s in enumerate(cands):
            cid = f"p{i + 1:02d}"; rel = f"確認/{sub}/{name}_{cid}.jpg"
            k, j = s["k"], s["j"]
            others = [P.box[k, x] for x in range(int(P.n[k])) if x != j and P.overlap(k, j) > 0 and
                      not np.isnan(P.box[k, x]).any()]
            others = [o for o in others if _touch(o, s["box"])]
            save_photo(cap, P, k, s["box"], w.dir / rel, others=others, j=j)
            L.append({"id": cid, "t": round(s["t"], 3), "k": int(k), "j": int(j), "box": s["box"], "画像": rel, "理由": s["理由"],
                      "かたまり": int(s["tid"]), "仲間": s["g"], "似ている度合い": round(s["own"], 3), "重なり": round(s["ov"], 2)})
        people[name] = L; n_all += len(L)
        print(f"{name}: {len(L)}枚 {dict(Counter(_kind(c['理由']) for c in L))}", flush=True)
    D = {"種類": "同じ人", "作品": w.song, "登録": Path(reg_path).name, "名前の候補": [[n, em.get(n, "")] for n in names],
         "説明": "名前ごとに、その人として付けた写真。違う写真に印を付けて、本当は誰かを答える。かたまり・仲間は 段階2 の番号",
         "人": people}
    p = w.path(tagged("同じ人かの確認の候補.json", tag)); write_json(p, D)
    return p, n_all, people


def _touch(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _kind(why):
    return "ほかの人に近い" if why.endswith("に近い") else ("仲間の写真" if why.startswith("仲間 ") else why)


# ---------------------------------------------------------------- --apply
def pick_samples(w, rows, confirmed, n, swap=3):
    """見本: register_people.py の pick_samples（段階3と同じ選び方）で n 個選び、確かめて合っていた写真を swap 個まで
    時刻のいちばん近いものと入れ替える（ほかの人と重ならず、画面の端で切れていないものだけ）"""
    import register_people as R3
    PR = R3.People(w)
    items = sorted({(k, j) for k, j, _, _ in rows})
    base = R3.pick_samples(PR, items, n, 0.4, 0.01)
    have = {(s["k"], s["j"]) for s in base}
    ok = [(k, j) for k, j in sorted(confirmed) if (k, j) in set(items) and (k, j) not in have
          and not np.isnan(PR.box[k, j]).any() and PR.crowd(k, j) < 0.05 and not PR.edge(k, j)]
    used = 0
    for k, j in ok:
        if used >= swap or not base: break
        t = float(PR.t[k])
        free = [i for i, s in enumerate(base) if not s.get("確かめた")]
        if not free: break
        if any(abs(s["t"] - t) < 2.0 for s in base if s.get("確かめた")): continue
        i = min(free, key=lambda i: abs(base[i]["t"] - t))
        base[i] = {"t": round(t, 3), "k": int(k), "j": int(j), "box": [round(float(v), 1) for v in PR.box[k, j]],
                   "似ている度合い": None, "重なり": round(PR.crowd(k, j), 3), "確かめた": True}
        used += 1
    for s in base:
        s.setdefault("確かめた", (s["k"], s["j"]) in confirmed)
    base.sort(key=lambda s: s["t"])
    return base


def add_hard(w, tag, 元, hard):
    """2026-12-09 使用者「難しい例」: 姿勢がいつもと違い人でも判断しにくいが、使用者が本人と確かめた写真。正解データ/難しい例.json に足す
    （同じ元・時刻・名前は置き換える）。見本と評価で優先して使う"""
    if not hard: return None
    p = w.path("正解データ") / tagged("難しい例.json", tag); p.parent.mkdir(exist_ok=True)
    D = load_json(p, {}) or {}
    keys = {(e["元"], round(e["t"], 2), e["名前"]) for e in hard}
    D["例"] = sorted([e for e in D.get("例", []) if (e.get("元"), round(e.get("t", -1), 2), e.get("名前")) not in keys] + list(hard),
                    key=lambda e: (e["t"], e["名前"]))
    D["説明"] = "難しい例: 姿勢がいつもと違い、人でも簡単には判断できないが、使用者が本人と確かめた写真（正解）。k, j は 人.npz のコマと番号"
    write_json(p, D)
    return p


def apply(w, a, tag, reg_path, progress):
    reg = load_json(reg_path)
    C = load_json(w.path(tagged("同じ人かの確認の候補.json", tag)))
    ans_path = w.path(tagged("同じ人かの確認の答え.json", tag))
    if not reg or not C: sys.exit("登録か候補がありません（先に --work だけで候補を作る）")
    # 答えが無いまま --apply すると「誰も確かめていない」で段階が済みになってしまうので止める（register_people.py と同じ扱い。2026-12-05 通し試し）
    if not ans_path.exists(): raise FileNotFoundError(f"{ans_path.name} がありません（verify.html で確かめて保存してください）")
    ans = load_json(ans_path, {}) or {}
    names = list(reg["名前"])
    reg = {"名前": {n: [int(g) for g in gs] for n, gs in reg["名前"].items()}, "かたまり": dict(reg.get("かたまり") or {}),
           **{k: v for k, v in reg.items() if k not in ("名前", "かたまり")}}
    確定L, 違うL, 隠れL, 難しいL = [], [], [], []
    wrong = []                                          # (名前, 候補, 本当は)
    by_tid = defaultdict(list); by_group = defaultdict(list)   # (元の名前, 答え, 本当は)
    for name, L in C["人"].items():
        A = ans.get(name)
        if A is None: continue   # 開いていない人は確かめていない（「合っている」にしない）
        for c in L:
            r = A.get(c["id"]) or {}
            ok = r.get("答え", "合っている") != "違う"; real = r.get("本当は") or "分からない"
            e = {"t": c["t"], "k": c["k"], "j": c["j"], "元": "3.5"}
            mark = r.get("印")   # 2026-12-09: 合っているの印 ほぼ隠れ（大きく隠れているが枠は本人）・難しい（姿勢が違うが本人）
            if ok:
                確定L.append({**e, "名前": name, **({"印": mark} if mark else {})})
                if mark == "難しい": 難しいL.append({**e, "名前": name, "box": c.get("box"), "かたまり": c.get("かたまり")})
            else:
                違うL.append({**e, "名前": name, "本当は": real}); wrong.append((name, c, real))
                if real in names: 確定L.append({**e, "名前": real})
                elif real == "隠れている": 隠れL.append({"t": c["t"], "名前": name, "元": "3.5"})
                if real in names and r.get("本人は後ろに隠れている"):  # 枠は前の人に取られ、本人はその後ろに隠れている
                    隠れL.append({"t": c["t"], "名前": name, "元": "3.5", "前の人": real})
            by_tid[c["かたまり"]].append((name, "合っている" if ok else "違う", None if ok else real))
            if c.get("仲間") is not None: by_group[(name, int(c["仲間"]))].append((ok, None if ok else real))
    # 仲間ごと付け替え: 確かめた写真が2枚以上で、全部「違う」で同じ本当の名前
    moved = []
    for (name, g), L in by_group.items():
        reals = {r for ok, r in L}
        if len(L) >= 2 and not any(ok for ok, _ in L) and len(reals) == 1:
            real = reals.pop()
            if g in reg["名前"].get(name, []):
                reg["名前"][name].remove(g)
                if real in names: reg["名前"].setdefault(real, []).append(g)
                else:  # 分からない・2人・隠れている: 仲間の全かたまりを名前なしに
                    for tid in Reg(w, {"名前": {}}).groups[g]["かたまり"]: reg["かたまり"][str(tid)] = real
                    if g not in reg.setdefault("分からない", []): reg["分からない"].append(g)
                moved.append({"仲間": g, "前": name, "後": real})
    # かたまりごとの付け替え（仲間ごと動かしたものと同じなら書かない）
    R0 = Reg(w, reg); own = R0.owner(); fixed = []
    for tid, L in by_tid.items():
        bad = [r for _, x, r in L if x == "違う"]
        if not bad: continue
        good = [n for n, x, _ in L if x == "合っている"]
        cnt = Counter(bad).most_common()
        new = cnt[0][0] if (len(cnt) == 1 or cnt[0][1] > cnt[1][1]) and len(bad) > len(good) else "分からない"
        if own.get(tid) == new: continue
        reg["かたまり"][str(tid)] = new; fixed.append({"かたまり": tid, "前": L[0][0], "後": new})
    reg["説明"] = ("名前 → 仲間の番号。かたまり: かたまりごとの付け替え（仲間の名前より優先。"
                 "分からない・2人・隠れている はどの名前にも入れない）。3.5 同じ人かの確認 で直した")
    progress(60, "見本を作り直している")
    R = Reg(w, reg); rows = R.rows(names)
    conf = defaultdict(set)
    for e in 確定L:
        if e.get("印") != "ほぼ隠れ": conf[e["名前"]].add((e["k"], e["j"]))  # 大きく隠れた写真は見た目の見本にしない（位置の答えには使う）
    samples = {}
    for name in names:
        samples[name] = pick_samples(w, rows[name], conf[name], a.samples)
    S = {"説明": "名前ごとの見本（体の枠と、人.npz の k, j）。3.5 同じ人かの確認 の答えで作り直した。確かめた = 利用者が合っていると答えた写真",
         "見本": samples}
    write_json(w.path(tagged("登録.json", tag)), reg)
    write_json(w.path(tagged("見本.json", tag)), S)
    pc = add_confirmed(w, tag, "3.5", 確定L, 隠れL, 違うL)
    add_hard(w, tag, "3.5", 難しいL)
    if not tag:
        from progress_log import record
        for name, c, real in wrong:
            record(w, STAGE, "同じ人ではなかった", 分類="利用者の直し", 時刻=c["t"], 名前=name, 枠=c["box"],
                   AI=name, 利用者=real, 値={"id": c["id"], "k": c["k"], "j": c["j"], "かたまり": c["かたまり"], "仲間": c.get("仲間"),
                                          "理由": c["理由"], "box": c["box"]})
    return {"確かめた": sum(len(L) for n, L in C["人"].items() if n in ans), "違う": len(wrong),
            "ほぼ隠れ": sum(e.get("印") == "ほぼ隠れ" for e in 確定L), "難しい": len(難しいL),
            "仲間ごと付け替え": moved, "かたまりの付け替え": len(fixed), "見本": {n: len(v) for n, v in samples.items()}, "確定": pc.name}



# ---------------------------------------------------------------- 試しの登録
def make_test_registration(w, tag):
    """一人を追う_結果/全員_見本.json（使用者が確かめた見本）の時刻と枠に重なる 人.npz の人 → そのかたまりの仲間に、多い方の名前を付ける"""
    P = People(w); R = Reg(w, {"名前": {}})
    tid_of = {}
    for tid, tr in R.tracks.items():
        for k, j in tr["コマ"]: tid_of[(k, j)] = tid
    S = load_json(TOOLS / "一人を追う_結果" / "全員_見本.json")["見本"]
    votes = defaultdict(Counter)
    for name, L in S.items():
        for s in L:
            k = P.k_of(s["t"]); j = P.j_of(k, s["box"])
            if j is None: continue
            g = R.group_of.get(tid_of.get((k, j)))
            if g is not None: votes[g][name] += 1
    reg = {n: [] for n in S}
    for g, c in sorted(votes.items()): reg[c.most_common(1)[0][0]].append(g)
    out = {"説明": "試し（verify_same.py --make-test-registration）: 全員_見本.json の時刻と枠に重なる仲間に名前を付けた",
           "名前": reg, "票": {str(g): dict(c) for g, c in sorted(votes.items())}}
    p = w.path(tagged("登録.json", tag)); write_json(p, out)
    return p, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--apply", action="store_true", help="答えを 登録・見本・確定 に入れる")
    ap.add_argument("--registration", default=None, help="登録のファイル（作品のフォルダから）。既定 登録.json。名前に _試し… があれば試し")
    ap.add_argument("--tag", default=None, help="出力の名前に付ける印（試しは _試し）")
    ap.add_argument("--make-test-registration", action="store_true", help="試しの登録（登録_試し.json）を作る")
    ap.add_argument("--n", type=int, default=24, help="一人あたりの写真の数")
    ap.add_argument("--spread", type=int, default=12, help="そのうち時間を散らす数")
    ap.add_argument("--gap", type=float, default=1.0, help="写真どうしの時刻の間（秒）")
    ap.add_argument("--samples", type=int, default=9, help="作り直す見本の数（一人あたり。register_people.py の --n と同じ）")
    a = ap.parse_args()
    w = Work(a.work)
    stem = Path(a.registration).stem if a.registration else ""
    tag = a.tag if a.tag is not None else (stem[stem.index("_試し"):] if "_試し" in stem else "")
    reg_path = w.path(a.registration or tagged("登録.json", tag))
    if not a.registration and tag and not a.apply and not reg_path.exists() and w.path("登録.json").exists():
        reg_path = w.path("登録.json")

    def progress(pct, msg, **k):
        if tag: print(f"[{JOB}{tag}] {pct:.0f}% {msg}", flush=True)
        else: w.progress(JOB, pct, msg, **k)

    if a.make_test_registration:
        p, out = make_test_registration(w, tag or "_試し3.5")
        print(p, {n: v for n, v in out["名前"].items()}); return
    T0 = time.time()
    try:
        progress(1, "答えを入れている" if a.apply else "写真を選んでいる")
        with timer(w, tag, STAGE, 装置="CPU", 段="答えを入れる" if a.apply else "候補") as tm:
            if a.apply:
                res = apply(w, a, tag, reg_path, progress); tm.update({"違う": res["違う"]})
                msg = f"違う {res['違う']}枚、仲間ごと付け替え {len(res['仲間ごと付け替え'])}、かたまりの付け替え {res['かたまりの付け替え']}"
                if not tag:
                    w.stage_done(STAGE, 違う=res["違う"], 仲間ごと付け替え=len(res["仲間ごと付け替え"]),
                                 かたまりの付け替え=res["かたまりの付け替え"], 秒数=round(time.time() - T0, 1))
                print(res, flush=True)
            else:
                p, n_all, people = make(w, a, tag, reg_path, progress); tm["写真"] = n_all
                msg = f"{len(people)}人・{n_all}枚の写真ができた（verify.html で確かめる）"
                print(p, flush=True)
        progress(100, msg, done=True)
    except SystemExit as e:
        progress(0, str(e), error=str(e)); raise
    except Exception as e:
        progress(0, "エラー", error=repr(e)); raise


if __name__ == "__main__":
    main()
