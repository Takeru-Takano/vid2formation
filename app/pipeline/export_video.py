#!/usr/bin/env python3
"""製品の段階7「完成動画」（スコープ2、2026-12-08）: フォーメーション.json と動画から、縦型の完成動画（MP4）を作る。

上に練習動画、下にフォーメーション図（render_video.py と同じ見た目。画面の外の人は移動中は描かず、区間の途中は薄く）。
  python pipeline/export_video.py --work <曲> [--data <json>] [--out <mp4>]
既定: projects/<曲>/フォーメーション.json（編集画面 ?project=<曲> で直して保存した物）→ projects/<曲>/仕上げ/<曲>_完成_<日時>.mp4
（sample_song の本体で作るときは --data app/sample_song_反転_フォーメーション.json）。動画は Git に入らない。
一人だけ動ける（JSON の free）の人は、動ける間だけ映像の足元（作品の {名前}_追跡.json と 床.json）を追う（free_mover.py）。
"""
import argparse, datetime, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from project import Work  # noqa: E402

JOB = "完成動画"; STAGE = "7 完成動画"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True); ap.add_argument("--data"); ap.add_argument("--out")
    ap.add_argument("--kp", help="体の点.npz（一人だけ動ける人の、足が隠れた枠の靴底に使う。既定: 作品の 体の点.npz か、--data の名前の フォーメーション→体の点）")
    ap.add_argument("--free-blend", type=float, default=0.5, help="一人だけ動ける区間の境目で、形の点 ↔ 足元 を混ぜる秒数")
    a = ap.parse_args()
    w = Work(a.work); T0 = time.time()
    try:
        data = Path(a.data).resolve() if a.data else w.path("フォーメーション.json")
        if not data.exists(): raise FileNotFoundError(f"{data.name} がありません（段階6 で作ってください）")
        out = Path(a.out).resolve() if a.out else w.path("仕上げ") / f"{a.work}_完成_{datetime.datetime.now():%Y%m%d-%H%M}.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        w.progress(JOB, 0, "書き出しを始める")
        with w.timer(STAGE, 装置="CPU"):
            # 一人だけ動ける（free）の人は、動ける間だけ映像の足元を追う（作品の 追跡・床.json・体の点。2026-12-09）
            kp = Path(a.kp).resolve() if a.kp else next((q for q in (w.path("体の点.npz"), data.with_name(data.name.replace("フォーメーション", "体の点")).with_suffix(".npz"))
                                                         if q.exists() and q.suffix == ".npz"), None)
            extra = ["--track-dir", str(w.dir), "--free-blend", str(a.free_blend)] + (["--kp", str(kp)] if kp else [])
            p = subprocess.Popen([sys.executable, "render_video.py", str(w.video()), str(data), str(out), *extra], cwd=str(HERE.parent),
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            last = ""
            for line in p.stdout:
                last = line.strip() or last
                m = re.match(r"(\d+)/(\d+)", last)
                if m: w.progress(JOB, round(99 * int(m.group(1)) / max(1, int(m.group(2)))), f"書き出し {m.group(1)}/{m.group(2)} コマ")
            if p.wait() != 0: raise RuntimeError(f"render_video.py が止まった: {last}")
        rel = out.relative_to(w.dir) if out.is_relative_to(w.dir) else out
        w.stage_done(STAGE, 動画=str(rel), 元=data.name, 秒数=round(time.time() - T0, 1))
        w.progress(JOB, 100, f"できた: {rel}", done=True); print("完成:", out)
    except Exception as e:
        w.progress(JOB, 0, "失敗", error=f"{type(e).__name__}: {e}"); raise


if __name__ == "__main__":
    main()
