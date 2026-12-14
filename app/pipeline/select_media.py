"""素材を選ぶ（段階 0）: 曲を選び、反転後の動画を用意して作品を作る。

  python select_media.py --list
  python select_media.py --song sample_song [--from 反転前]

videos/raw/ にあれば反転前、videos/flipped/（<曲>_反転.mp4）にあれば反転後。
反転前を選んでも反転後があればそれを使う。無ければ ffmpeg で左右反転して作る。
"""
import argparse, os, shutil, subprocess, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from project import Work, songs, ROOT, RAW, FLIP, VIDEO_EXT, WORKS  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402

STAGE = "0 素材"
JOB = "素材を選ぶ"


def _info(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened(): raise RuntimeError(f"動画を開けません: {path}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"fps": fps, "コマ数": n, "長さ": n / fps if fps else 0.0, "幅": w, "高さ": h}


def black_bars(path, frames=8, thresh=12):
    """動画の中ほど（20〜80%）から数コマを取って平均し、行の明るさ平均が thresh 以下の上下を黒い帯とする。
    （sample_song は始めの数秒が帯の無いタイトル画面なので、最初のコマでは測れない）(映像の上の行, 下の行)"""
    cap = cv2.VideoCapture(str(path)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); acc = []
    for i in np.linspace(n * 0.2, n * 0.8, frames).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, f = cap.read()
        if ok: acc.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32))
    cap.release()
    if not acc: return None, None
    rows = np.mean(acc, axis=0).mean(axis=1)
    lit = np.where(rows > thresh)[0]
    if len(lit) == 0: return 0, len(rows) - 1
    return int(lit[0]), int(lit[-1])


def _has_audio(src):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                        "-of", "csv=p=0", str(src)], capture_output=True, text=True)
    return bool(r.stdout.strip())


def _run_ffmpeg(cmd, total_sec, on_progress):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    for line in p.stdout:
        if line.startswith("out_time_us=") or line.startswith("out_time_ms="):
            try: sec = int(line.split("=")[1]) / 1e6
            except ValueError: continue
            if total_sec > 0: on_progress(min(99.0, sec / total_sec * 100))
    err = p.stderr.read(); p.wait()
    return p.returncode, err


def make_flipped(src, dst, on_progress=lambda pct: None):
    """src を左右反転して dst に書く（一時ファイル経由）。使った装置 "GPU" か "CPU" を返す。"""
    src, dst = Path(src), Path(dst); dst.parent.mkdir(parents=True, exist_ok=True)
    total = _info(src)["長さ"]
    audio = ["-map", "0:a", "-c:a", "copy"] if _has_audio(src) else []
    tmp = dst.with_name(dst.stem + ".tmp.mp4")
    encs = [("GPU", ["-c:v", "h264_nvenc", "-cq", "19", "-preset", "p5", "-pix_fmt", "yuv420p"]),
            ("CPU", ["-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p"])]
    last_err = ""
    for dev, enc in encs:
        cmd = ["ffmpeg", "-hide_banner", "-y", "-i", str(src), "-vf", "hflip", "-map", "0:v:0", *enc, *audio,
               "-movflags", "+faststart", "-progress", "pipe:1", "-nostats", str(tmp)]
        rc, err = _run_ffmpeg(cmd, total, on_progress)
        if rc == 0 and tmp.exists():
            os.replace(tmp, dst); return dev
        last_err = err
        if tmp.exists(): tmp.unlink()
    raise RuntimeError("ffmpeg で反転できませんでした: " + last_err[-500:])


def select(曲, 元="反転後"):
    """曲を選んで作品を作る。元 = "反転後" または "反転前"（利用者が選んだ側）。Work を返す。"""
    if 元 not in ("反転後", "反転前"): raise ValueError("元は 反転後 か 反転前")
    ent = next((s for s in songs() if s["曲"] == 曲), None)
    if ent is None: raise FileNotFoundError(f"素材がありません: {曲}")
    before, after = ent["反転前"], ent["反転後"]
    made = False; dev = "なし"
    w = Work(曲, create=True)
    w.progress(JOB, 0, f"{曲} を選んだ（{元}）")
    with w.timer(STAGE, 装置="CPU") as tm:
        if after is None:
            if before is None: raise FileNotFoundError(f"素材がありません: {曲}")
            dst = FLIP / f"{曲}_反転.mp4"
            w.progress(JOB, 1, "反転後が無いので左右反転を作っている")
            dev = make_flipped(ROOT / before, dst, lambda p: w.progress(JOB, 1 + p * 0.97, "左右反転を作っている"))
            tm["装置"] = dev; made = True
            after = dst.relative_to(ROOT).as_posix()
        vid = ROOT / after
        info = _info(vid); top, bottom = black_bars(vid)
        tm["コマ数"] = info["コマ数"]; tm["反転を作った"] = made
    w.settings.update({"曲": 曲, "動画": after, "元の動画": after, "反転前": before, "反転は自分で作ったか": made,
                       "fps": info["fps"], "コマ数": info["コマ数"], "長さ": round(info["長さ"], 3),
                       "幅": info["幅"], "高さ": info["高さ"], "映像の上の行": top, "映像の下の行": bottom})
    w.settings.pop("トリミング", None)
    w.settings.get("段階", {}).pop("1 トリミング", None)
    w.stage_done(STAGE, 反転を作った=made)
    w.progress(JOB, 100, "素材を選んだ", done=True)
    return w


def main():
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true"); ap.add_argument("--song")
    ap.add_argument("--from", dest="src", default="反転後", choices=["反転前", "反転後"])
    a = ap.parse_args()
    if a.list:
        for s in songs():
            print(f"{s['曲']}\t反転前={s['反転前'] or '-'}\t反転後={s['反転後'] or '-'}\t作品={'あり' if s['作品がある'] else 'なし'}")
    elif a.song:
        try:
            w = select(a.song, a.src); s = w.settings
        except (Exception, SystemExit) as e:  # 失敗を 処理.json に残す（ほかの道具と同じ。作品のフォルダができていれば。2026-12-05 通し試し）
            if not (isinstance(e, SystemExit) and e.code in (0, None)) and (WORKS / a.song).is_dir():
                try: Work(a.song, create=True).progress(JOB, 0, "失敗", error=str(e) if isinstance(e, SystemExit) else f"{type(e).__name__}: {e}")
                except Exception: pass
            raise
        print(f"動画={s['動画']} 反転を作った={s['反転は自分で作ったか']} fps={s['fps']:.3f} {s['幅']}x{s['高さ']} "
              f"コマ数={s['コマ数']} 長さ={s['長さ']}秒 映像の行={s['映像の上の行']}〜{s['映像の下の行']}")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
