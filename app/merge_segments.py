#!/usr/bin/env python3
"""同じ形の区間をまとめる（2026-12-08 使用者 C3「よい。しかしまとめてみんな同じ方向に動いてる時はフォーメーションも同じ形で動かす」）

フォーメーション（本体）の隣り合う 2 つの区間（どちらも by="AI"、間が --gap 秒以下）で、全員の点の差から
全員に共通の動き（差の中央値）を引いた残りが、どの人も --tol マス以下なら「同じ形」とみなす。
  ・共通の動きが --still マス未満（止まったまま）: 1 つの区間にまとめる（前の区間を後ろの区間の終わりまで伸ばし、後ろを消す）。
    g30・g31（点が 1 人も動いていない同じ形を 2 つに分けていた。使用者 A5「g31 もっと前から止まってる」）。
  ・全員が同じ向きに動いている: まとめずに、後ろの区間の点を「前の形 ＋ 共通の動き」にそろえる（形を保って動かす。0.5 マスに寄せる）。
人が動かした点を含む区間（履歴/人間編集後 と比べて守る点）は触らない（--keep-human、既定 入）。マス目の数は変えない。

使い方:
  python app/merge_segments.py [--本体 <json>] [--out <json>] [--tol 0.5] [--still 0.25] [--gap 1.0] [--dry-run] [--no-record]
本体を上書きするときは version_log.py で版を残す（--no-record で残さない）。
"""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
from common import open  # noqa: E402

fm = lambda x: f"{int(x // 60)}:{x % 60:05.2f}"


def snap(v, g=0.5):
    return [round(round(x / g) * g, 3) for x in v]


def protected_check(V=None):
    """追跡からフォーメーションを上書き.py と同じ守り方（人が動かした点。守りを外す点.txt と g24:member_k・g43:member_a は外す）"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("ow", TOOLS / "追跡からフォーメーションを上書き.py"); ow = importlib.util.module_from_spec(spec); spec.loader.exec_module(ow)
    edits, _ = ow.collect_human_edits(TOOLS.parent / "projects" / "_history" / "sample_song")
    nid = {d["id"]: d["name"] for d in (V or {}).get("dancers", [])}
    un = {tuple(x.split(":", 1)) for x in (TOOLS.parent / "projects/sample_song/段階B_評価/守りを外す点.txt").read_text(encoding="utf-8").split()} | {("g24", "member_k"), ("g43", "member_a")}
    # 2026-12-08 夜: 人が直した印（conf「人」）の点は、守りを外す一覧に入っていても守る
    return lambda f, name: any((f.get("conf") or {}).get(d) == "人" for d, p in f.get("pos", {}).items() if p and nid.get(d) == name) or ((f["id"], name) not in un and ow.is_protected(f, name, edits))


def merge(V, tol=0.5, still=0.25, gap=1.0, from_sec=0.0, verbose=True, prot=None):
    """V（本体）を直す。(まとめた, 形をそろえた, 触らなかった組の数) を返す"""
    a = argparse.Namespace(tol=tol, still=still, gap=gap, from_sec=from_sec)
    nm = {d["id"]: d["name"] for d in V["dancers"]}
    F = sorted(V["formations"], key=lambda f: f["start"]); merged, moved = [], []; prot = prot or protected_check(V); n_skip = 0  # prot: 守る点の判定（製品の新しい曲では人の直しが無いので polish_formation.py が渡す）
    i = 0
    while i < len(F) - 1:
        f, g = F[i], F[i + 1]
        if f["start"] < a.from_sec or f.get("by") != "AI" or g.get("by") != "AI" or g["start"] - f["end"] > a.gap:
            i += 1; continue
        ids = [d for d in nm if f["pos"].get(d) and g["pos"].get(d)]
        if len(ids) < max(3, len(nm) // 2) or len(ids) != len([d for d in nm if f["pos"].get(d)]) or len(ids) != len([d for d in nm if g["pos"].get(d)]):
            i += 1; continue  # 点のある人が違う（出入りがある）所は触らない
        D = np.array([[g["pos"][d][0] - f["pos"][d][0], g["pos"][d][1] - f["pos"][d][1]] for d in ids])
        t = np.median(D, axis=0); r = np.hypot(*(D - t).T)
        if r.max() > a.tol:
            i += 1; continue
        pr = [nm[d] for d in ids if prot(f, nm[d]) or prot(g, nm[d])]
        if pr and not (np.hypot(*t) < a.still and all(np.hypot(*(D[k])) <= a.tol for k, d in enumerate(ids) if nm[d] in pr)):
            n_skip += 1; verbose and print(f"  触らない（人が動かした点 {'・'.join(pr)}）: {f['id']}＋{g['id']} {fm(f['start'])}", flush=True); i += 1; continue
        # 人が動かした点を含んでも、止まったままで、その人たちの点の差が --tol 以下ならまとめてよい（g30・g31 は使用者が C3 でまとめてよいと答えた。前の区間の点を残す）
        if np.hypot(*t) < a.still:
            merged.append((f["id"], g["id"], fm(f["start"]), fm(g["end"]), round(float(r.max()), 2)))
            f["end"] = g["end"]; f["note"] = (f.get("note", "") + f"（同じ形の {g['id']} をまとめた 2026-12-08）").strip()
            V["formations"] = [x for x in V["formations"] if x is not g]; F.pop(i + 1)
            continue  # まとめた区間と次の区間も比べる
        new = {d: snap([f["pos"][d][0] + t[0], f["pos"][d][1] + t[1]]) for d in ids}
        ch = sum(1 for d in ids if new[d] != g["pos"][d])
        if ch:
            moved.append((g["id"], fm(g["start"]), [round(float(x), 2) for x in t], ch, round(float(r.max()), 2)))
            for d in ids: g["pos"][d] = new[d]
            g["note"] = (g.get("note", "") + f"（{f['id']} の形を共通の動き {[round(float(x), 2) for x in t]} でずらしてそろえた 2026-12-08）").strip()
        i += 1
    return merged, moved, n_skip


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--本体", default=str(TOOLS / "sample_song_反転_フォーメーション.json"))
    ap.add_argument("--out"); ap.add_argument("--tol", type=float, default=0.5); ap.add_argument("--still", type=float, default=0.25)
    ap.add_argument("--gap", type=float, default=1.0); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--from-sec", type=float, default=0.0)
    a = ap.parse_args()
    src = Path(a.本体); V = json.load(open(src))
    merged, moved, n_skip = merge(V, a.tol, a.still, a.gap, a.from_sec)
    F = V["formations"]
    for m in merged: print(f"  まとめた: {m[0]}＋{m[1]}  {m[2]}〜{m[3]}（残りの差の最大 {m[4]} マス）")
    for m in moved: print(f"  形をそろえた: {m[0]} {m[1]} 共通の動き {m[2]}、点 {m[3]} 個（残りの差の最大 {m[4]} マス）")
    print(f"人が動かした点を含むので触らなかった組 {n_skip}")
    print(f"まとめた {len(merged)}・形をそろえた {len(moved)}（区間 {len(F) + len(merged)} → {len(F)}）")
    if a.dry_run: return
    dst = Path(a.out) if a.out else src
    json.dump(V, open(dst, "w"), ensure_ascii=False, indent=1); print("書き出し:", dst)
    if not a.out and not a.no_record:
        subprocess.run([sys.executable, str(TOOLS / "version_log.py"), str(src), "AI", f"同じ形の区間をまとめた（まとめた {len(merged)}・形をそろえた {len(moved)}）"], check=False)


if __name__ == "__main__":
    main()
