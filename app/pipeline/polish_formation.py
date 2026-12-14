#!/usr/bin/env python3
"""製品の段階6 の続き「図を仕上げる」（2026-12-08 計画 段階7。sample_song の本体で採った直しを、新しい曲の フォーメーション.json にも入れる）

projects/<曲>/フォーメーション.json（build_formation.py の出力）に、次の 3 つを入れる。点の位置と区間の始まりは
同じ形をまとめる所のほかは変えない。前の版は 履歴/ に残す。
  1. 同じ形の隣り合う区間をまとめる（merge_segments.py。使用者 C3、採用の記録 72）
  2. 画面の外の時間（offscreen_time.py。移動中は描かない・区間の途中は薄く。確認2 B・C4、採用の記録 49・75）
  3. 点の確かさ 高/中/低（区間でその人が見えていた割合。編集画面の「図に信頼度の印を表示」で出る。採用の記録 74）
使い方: python pipeline/polish_formation.py --work <曲> [--in <json>] [--out <json>] [--no-merge] [--offscreen-min 0.5]
sample_song の本体の 追跡からフォーメーションを上書き.py も、最後にここの finish() を呼ぶ（2026-12-08 夜 計画 D17。前は同じ処理が 2 か所にあった）。
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from project import Work  # noqa: E402
from common import open  # noqa: E402
import merge_segments as ms  # noqa: E402
import offscreen_time as ow  # noqa: E402

JOB = "図を仕上げる"; STAGE = "6 フォーメーション"


def _iou(p, q):
    w = min(p[2], q[2]) - max(p[0], q[0]); h = min(p[3], q[3]) - max(p[1], q[1])
    if w <= 0 or h <= 0: return 0.0
    return w * h / ((p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - w * h)


def confidence(V, track_dir, hi=0.8, mid=0.5, share=0.2):
    """区間でその人が見えていた割合で 高/中/低。2026-12-08 夜（採用の記録 89）: 区間のコマのうち、ほかの人の枠と IoU 0.5 以上で
    重なる割合が share を超える人は 1 段下げる（2 人で同じ人を追っている。2:21 member_dはmember_kと 11/12 コマ重なっていた）。
    使用者の答え（E の答えと直した 10 形の点）で、確かめる用の「誤りを高と言った」 7/19 → 5/19、「正しいを高・中」 21/28 のまま"""
    nm = {d["id"]: d["name"] for d in V["dancers"]}; cnt = {"高": 0, "中": 0, "低": 0}; TRK = {}; BX = {}
    for n in nm.values():
        p = Path(track_dir) / f"{n}_追跡.json"
        if p.exists(): J = json.load(open(p)); TRK[n] = (np.asarray(J["t"], float), J["state"]); BX[n] = J.get("box")
    def shared(n, ks):
        if share <= 0 or not BX.get(n): return 0.0
        sh = 0
        for k in ks:
            b = BX[n][k] if k < len(BX[n]) else None
            if b and any(m != n and BX.get(m) and k < len(BX[m]) and BX[m][k] and TRK[m][1][k] in ("見えている", "隠れている") and _iou(b, BX[m][k]) >= 0.5 for m in TRK): sh += 1
        return sh / max(1, len(ks))
    down = {"高": "中", "中": "低", "低": "低"}
    for f in V["formations"]:
        cf = {}
        for d, p in f["pos"].items():
            n = nm.get(d)
            if not p or n not in TRK: continue
            if (f.get("conf") or {}).get(d) == "人": cf[d] = "人"; cnt["人"] = cnt.get("人", 0) + 1; continue  # 人が直した印（編集画面の「全部直し終わった」）は残す
            T, S = TRK[n]; ks = np.where((T >= f["start"]) & (T <= f["end"]))[0]
            v = sum(S[k] == "見えている" for k in ks) / max(1, len(ks))
            c = "高" if v >= hi else "中" if v >= mid else "低"
            if shared(n, ks) > share: c = down[c]
            cf[d] = c; cnt[c] += 1
        if cf: f["conf"] = cf
    return cnt


def finish(V, track_dir, merge=True, prot=None, from_sec=0.0, offscreen_min=0.5, conf=True, log=print):
    """仕上げの 3 つを順に（同じ形をまとめる → 画面の外の時間 → 点の確かさ）。prot は守る点の判定（None で merge_segments.py の既定）。
    数を dict で返す。製品（新しい曲）と sample_song の本体（追跡からフォーメーションを上書き.py）の両方が使う"""
    R = {}
    if merge:
        n0 = len(V["formations"]); mg, mv, _ = ms.merge(V, from_sec=from_sec, verbose=False, prot=prot)
        R["まとめた"], R["そろえた"] = mg, mv
        log(f"  同じ形の区間をまとめた {len(mg)}（{'、'.join(m[0] + '＋' + m[1] for m in mg)}）・形をそろえた {len(mv)}（区間 {n0} → {len(V['formations'])}）")
    if offscreen_min > 0:
        n_off, _ = ow.apply(V, Path(track_dir), offscreen_min); R["画面の外"] = n_off
        log(f"  画面の外の時間（{offscreen_min:g} 秒以上） {n_off}（うち区間の途中で薄く {sum(1 for x in V.get('offscreen', []) if x.get('薄く'))}）")
    if conf:
        th = ((V.get("review") or {}).get("thresholds") or {}).get("位置") or {}
        hi, mid = th.get("高_見えた割合", 0.8), th.get("中_見えた割合", 0.5)
        R["確かさ"] = confidence(V, track_dir, hi, mid); log(f"  点の確かさ（区間で見えていた割合 高≥{hi}・中≥{mid}）: {R['確かさ']}")
    return R


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True); ap.add_argument("--in", dest="inp"); ap.add_argument("--out")
    ap.add_argument("--no-merge", action="store_true"); ap.add_argument("--offscreen-min", type=float, default=0.5)
    a = ap.parse_args()
    w = Work(a.work)
    with w.timer(STAGE, 装置="CPU", 段="仕上げ"):
        w.progress(JOB, 0, "読み込み")
        src = Path(a.inp) if a.inp else w.path("フォーメーション.json")
        V = json.load(open(src))
        w.progress(JOB, 30, "同じ形・画面の外・点の確かさ")
        R = finish(V, src.parent, merge=not a.no_merge, prot=lambda f, n: False, offscreen_min=a.offscreen_min)  # 新しい曲には人の直しが無い
        cnt = R["確かさ"]
        V["note"] = (V.get("note", "") + f"\npolish_formation.py: 同じ形をまとめ・画面の外の時間・点の確かさ（低 {cnt['低']}）").strip()
        out = Path(a.out) if a.out else src
        if not a.out:
            sys.path.insert(0, str(HERE)); import importlib; pf = importlib.import_module("build_formation")
            pf.keep_old(w, out)
        json.dump(V, open(out, "w"), ensure_ascii=False, indent=1); print("書き出し:", out)
    w.progress(JOB, 100, f"仕上げ 低 {cnt['低']}", done=True)


if __name__ == "__main__":
    main()
