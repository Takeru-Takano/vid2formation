#!/usr/bin/env python3
"""動画のトリミング（段階 1）: 反転後の動画の始まりと終わりを切り取り、作品で使う動画にする。

  python trim_video.py --work <曲> --start 10.5 --end 180.0
  python trim_video.py --work <曲> --skip      # トリミングせず元のまま進む
  python trim_video.py --work <曲> --reset     # トリミングを解除して元の動画に戻す

常に「元の動画」（トリミング前の反転動画）から切り出すので、何度でもやり直せる。
出力は videos/trimmed/<曲>_トリミング後.mp4。設定.json の「動画」「長さ」「コマ数」「映像の上の行/下の行」を更新する。
段階2（人を見つける）以降はこの切り取った動画をそのまま使う。
"""
import argparse, datetime, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from project import Work, ROOT, TRIM  # noqa: E402
from select_media import _info, black_bars, _has_audio, _run_ffmpeg  # noqa: E402

STAGE = "1 トリミング"
JOB = "トリミング"
OLD_OUT_NAME = "動画_トリミング.mp4"


def trim_out_path(song):
    """トリミング後動画の出力先パス（videos/trimmed/<曲>_トリミング後.mp4）"""
    return TRIM / f"{song}_トリミング後.mp4"


def _orig_video(w: Work):
    """元の動画（トリミング前の反転動画）の相対パスと絶対パスを返す。無ければ現在の動画を元の動画として記録する。"""
    rel = w.settings.get("元の動画") or w.settings.get("動画")
    if not rel:
        raise FileNotFoundError("設定.json に動画がありません（先に「0. 素材を選ぶ」を行ってください）")
    p = ROOT / rel
    if not p.exists():
        raise FileNotFoundError(f"元の動画が見つかりません: {p}")
    return rel, p


def make_trimmed(src, dst, start, end, on_progress=lambda pct: None):
    """src の start〜end 秒を再エンコードで切り出して dst に書く（フレーム精度）。使った装置 "GPU" か "CPU" を返す。"""
    src, dst = Path(src), Path(dst); dst.parent.mkdir(parents=True, exist_ok=True)
    dur = end - start
    audio = ["-map", "0:a", "-c:a", "aac", "-b:a", "192k"] if _has_audio(src) else []
    tmp = dst.with_name(dst.stem + ".tmp.mp4")
    encs = [("GPU", ["-c:v", "h264_nvenc", "-cq", "19", "-preset", "p5", "-pix_fmt", "yuv420p"]),
            ("CPU", ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p"])]
    last_err = ""
    for dev, enc in encs:
        cmd = ["ffmpeg", "-hide_banner", "-y", "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{dur:.3f}",
               "-map", "0:v:0", *enc, *audio, "-movflags", "+faststart", "-progress", "pipe:1", "-nostats", str(tmp)]
        rc, err = _run_ffmpeg(cmd, dur, on_progress)
        if rc == 0 and tmp.exists():
            os.replace(tmp, dst); return dev
        last_err = err
        if tmp.exists(): tmp.unlink()
    raise RuntimeError("ffmpeg でトリミングできませんでした: " + last_err[-500:])


def trim_work(song, start=0.0, end=None, skip=False, reset=False):
    w = Work(song)
    orig_rel, orig_path = _orig_video(w)

    if skip:
        w.progress(JOB, 0, "トリミングせず元のまま使う")
        w.settings.setdefault("元の動画", orig_rel)
        w.stage_done(STAGE, そのまま=True)
        w.progress(JOB, 100, "トリミングなし（元のまま）", done=True)
        return w

    if reset:
        w.progress(JOB, 0, "元の動画に戻している")
        with w.timer(STAGE, 装置="CPU", 内容="元に戻す") as tm:
            info = _info(orig_path); top, bottom = black_bars(orig_path)
            tm["コマ数"] = info["コマ数"]
            for old in (trim_out_path(song), w.path(OLD_OUT_NAME)):
                if old.exists():
                    h = w.path("履歴"); h.mkdir(exist_ok=True)
                    old.replace(h / f"{old.stem}_{datetime.datetime.now():%Y%m%d-%H%M%S}{old.suffix}")
        w.settings.update({"動画": orig_rel, "元の動画": orig_rel,
                           "fps": info["fps"], "コマ数": info["コマ数"], "長さ": round(info["長さ"], 3),
                           "幅": info["幅"], "高さ": info["高さ"], "映像の上の行": top, "映像の下の行": bottom})
        w.settings.pop("トリミング", None)
        w.settings.get("段階", {}).pop(STAGE, None)
        w.save()
        w.progress(JOB, 100, "元の動画に戻した", done=True)
        return w

    orig_info = _info(orig_path)
    orig_dur = orig_info["長さ"]
    s = max(0.0, float(start))
    e = orig_dur if end is None else min(orig_dur, float(end))
    if e - s < 0.5:
        raise ValueError(f"切り取る長さが短すぎます（開始 {s:.2f}秒、終了 {e:.2f}秒。0.5秒以上にしてください）")

    w.progress(JOB, 0, f"トリミングを始めます（{s:.1f}〜{e:.1f}秒）")
    dst = trim_out_path(song)
    with w.timer(STAGE, 装置="CPU") as tm:
        dev = make_trimmed(orig_path, dst, s, e, lambda p: w.progress(JOB, 1 + p * 0.94, f"トリミング中（{s:.1f}〜{e:.1f}秒）"))
        tm["装置"] = dev
        w.progress(JOB, 96, "動画の情報を読み直している")
        info = _info(dst); top, bottom = black_bars(dst)
        tm["コマ数"] = info["コマ数"]; tm["開始"] = round(s, 3); tm["終了"] = round(e, 3)

    rel = dst.relative_to(ROOT).as_posix()
    w.settings.update({"動画": rel, "元の動画": orig_rel,
                       "fps": info["fps"], "コマ数": info["コマ数"], "長さ": round(info["長さ"], 3),
                       "幅": info["幅"], "高さ": info["高さ"], "映像の上の行": top, "映像の下の行": bottom,
                       "トリミング": {"開始": round(s, 3), "終了": round(e, 3), "元の長さ": round(orig_dur, 3)}})
    w.stage_done(STAGE, 開始=round(s, 3), 終了=round(e, 3), 長さ=round(info["長さ"], 3), 装置=dev)
    w.progress(JOB, 100, f"トリミング完了（{s:.1f}〜{e:.1f}秒 → {info['長さ']:.1f}秒）", done=True)
    return w


def main():
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--start", type=float, default=0.0, help="始まり（秒）")
    ap.add_argument("--end", type=float, default=None, help="終わり（秒。省略時は最後まで）")
    ap.add_argument("--skip", action="store_true", help="トリミングせず元のまま進む")
    ap.add_argument("--reset", action="store_true", help="トリミングを解除して元の動画に戻す")
    a = ap.parse_args()
    try:
        w = trim_work(a.work, a.start, a.end, skip=a.skip, reset=a.reset)
        s = w.settings
        print(f"動画={s['動画']} 長さ={s['長さ']}秒 コマ数={s['コマ数']} トリミング={s.get('トリミング')}")
    except (Exception, SystemExit) as e:
        if not (isinstance(e, SystemExit) and e.code in (0, None)):
            try: Work(a.work).progress(JOB, 0, "失敗", error=str(e) if isinstance(e, SystemExit) else f"{type(e).__name__}: {e}")
            except Exception: pass
        raise


if __name__ == "__main__":
    main()
