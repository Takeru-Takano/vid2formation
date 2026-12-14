#!/usr/bin/env python3
"""画面の外の時間を書く（2026-12-07 使用者の確認2 B）

フォーメーションの「移動中」（前の区間の end 〜 次の区間の start）に、追跡で「画面の外」が続く人の時間を、
本体の "offscreen"（[{id, t0, t1, 側, by, note}]）に書く。編集画面と書き出し（editor.html の positionsAt）・
render_video.py は、移動中にこの時間に入っている人を描かない（前後の点の直線で舞台の中に描かれるのを防ぐ。#6 1:14.73 member_d・member_g）。
区間の数・点は変えない（区切りのずれ・点検に影響しない）。by="人間" の時間は残し、by="AI" の時間は毎回作り直す。

使い方:
  python app/offscreen_time.py [--本体 <json>] [--追跡 projects/sample_song] [--min 0.5] [--out <json>] [--dry-run]
  本体を上書きするときは version_log.py で版を残す（--no-record で残さない）。
追跡からフォーメーションを上書き.py も最後にこれを呼ぶ（--offscreen-min、0 で切）。
"""
import argparse, json, subprocess, sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))
from common import open  # noqa: E402

SIDE = {"画面の外（左）": "左", "画面の外（右）": "右", "画面の外（手前）": "手前", "画面の外（映っていない）": "映っていない", "画面の外（戻らない）": "戻らない"}


def offscreen_runs(track_dir, names):
    """名前 → [(側, t0, t1)]（追跡で「画面の外」が続く所。側が変わったら分ける）"""
    runs = {}
    for n in names:
        p = Path(track_dir) / f"{n}_追跡.json"
        if not p.exists(): continue
        D = json.load(open(p)); cur = None; rs = []
        for tt, s in zip(D["t"], D["state"]):
            off = bool(s) and s.startswith("画面の外")
            if off and cur and cur[0] == s: cur[2] = tt
            else:
                if cur: rs.append(tuple(cur))
                cur = [s, tt, tt] if off else None
        if cur: rs.append(tuple(cur))
        runs[n] = [(SIDE.get(s, s), t0, t1) for s, t0, t1 in rs]
    return runs


def compute(V, track_dir, min_sec=0.5):
    """V（本体）の移動中に入る画面の外の時間（by=AI）の一覧"""
    nm = {d["id"]: d["name"] for d in V["dancers"]}
    F = sorted(V["formations"], key=lambda f: f["start"])
    runs = offscreen_runs(track_dir, nm.values())
    out = []
    for i in range(len(F) - 1):
        f, g = F[i], F[i + 1]; g0, g1 = f["end"], g["start"]
        if g1 <= g0: continue
        for d, n in nm.items():
            p0, p1 = f.get("pos", {}).get(d), g.get("pos", {}).get(d)
            if not (p0 or p1): continue  # 前後どちらにも点が無ければもともと描かれない
            for side, t0, t1 in runs.get(n, []):
                o0, o1 = max(t0, g0), min(t1, g1)
                if o1 - o0 < min_sec: continue
                out.append({"id": d, "t0": round(o0, 3), "t1": round(o1, 3), "側": side, "by": "AI",
                            "note": f"{f['id']}→{g['id']} の移動中、追跡で画面の外（{side}）"})
    # 2026-12-08 使用者 C4「薄くする」: 区間の途中（形が続いている間）で画面の外にいる人は、点を消さずに薄く描く（"薄く": true）
    for f in F:
        for d, n in nm.items():
            if not f.get("pos", {}).get(d): continue
            for side, t0, t1 in runs.get(n, []):
                o0, o1 = max(t0, f["start"]), min(t1, f["end"])
                if o1 - o0 < 0: continue
                out.append({"id": d, "t0": round(o0, 3), "t1": round(o1, 3), "側": side, "by": "AI", "薄く": True,
                            "note": f"{f['id']} の途中、追跡で画面の外（{side}）。点を薄く描く（使用者 C4）"})
    return out


def apply(V, track_dir, min_sec=0.5):
    """V の offscreen を作り直す（人間の時間は残す）。(足した数, 消した AI の数) を返す"""
    old = V.get("offscreen") or []
    keep = [x for x in old if x.get("by") == "人間"]
    new = compute(V, track_dir, min_sec)
    V["offscreen"] = keep + new
    return len(new), len(old) - len(keep)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--本体", default=str(TOOLS / "sample_song_反転_フォーメーション.json"))
    ap.add_argument("--追跡", default=str(ROOT / "projects" / "sample_song"), help="{名前}_追跡.json のフォルダ")
    ap.add_argument("--min", type=float, default=0.5, help="移動中に画面の外がこの秒数以上続く所を書く")
    ap.add_argument("--out", help="別ファイルに書き出す（本体は変えない）")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-record", action="store_true")
    a = ap.parse_args()
    src = Path(a.本体); V = json.load(open(src))
    n_new, n_old = apply(V, a.追跡, a.min)
    nm = {d["id"]: d["name"] for d in V["dancers"]}
    fm = lambda x: f"{int(x // 60)}:{x % 60:05.2f}"
    for x in V["offscreen"]:
        print(f"  {fm(x['t0'])}〜{fm(x['t1'])} {nm.get(x['id'], x['id'])} {x.get('側', '')} {x.get('by')}")
    print(f"画面の外の時間: AI {n_new}（前の AI {n_old} を作り直した）、人間 {len(V['offscreen']) - n_new}")
    if a.dry_run: return
    dst = Path(a.out) if a.out else src
    json.dump(V, open(dst, "w"), ensure_ascii=False, indent=1)
    print(f"書き出し: {dst}")
    if not a.out and not a.no_record:
        subprocess.run([sys.executable, str(TOOLS / "version_log.py"), str(src), "AI", f"画面の外の時間を書いた（移動中 {n_new} 件、--min {a.min}）"], check=False)


if __name__ == "__main__":
    main()
