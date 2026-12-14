"""改善の記録（製品。使用者の方針: 直した所・おかしな所・対応できない所をためて改善に使う。このパソコンの中だけに置く）。

作品のフォルダに `記録.jsonl`（1件1行）と `記録の画像/<id>.jpg` を書く。

    from 改善の記録 import record, read
    record(w, "人を見つける", "見失った", 時刻=12.3, 名前="member_i", 画像=frame, 枠=[x0,y0,x1,y1], once=True)
    record(w, "確認", "名前の直し", 分類="利用者の直し", 時刻=5.0, 値={"前": "member_e", "後": "member_f"}, 利用者="member_e→member_f")
    record(w, "追跡", "画面の外", 時刻=30.0)      # 画像なし・時刻あり → 動画からそのコマを読んで保存
"""
import datetime, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from project import Work, now  # noqa: E402  (作品 が 共通.open も入れる)
from common import open  # noqa: E402

分類一覧 = ("利用者の直し", "おかしな所", "対応できない所", "利用者の気づき")
ファイル名 = "記録.jsonl"
画像の場所 = "記録の画像"
画像の長辺 = 320


def read(work):
    """作品の記録を全部（古い順）。壊れた行は飛ばす"""
    p = work.path(ファイル名)
    out = []
    if not p.exists(): return out
    for line in open(p):
        line = line.strip()
        if not line: continue
        try: out.append(json.loads(line))
        except ValueError: pass
    return out


def video_frame(work, 時刻):
    """作品の動画から、時刻（秒）のコマを BGR で読む。読めなければ None"""
    try:
        import cv2
        cap = cv2.VideoCapture(str(work.video()))
        if not cap.isOpened(): return None
        cap.set(cv2.CAP_PROP_POS_MSEC, float(時刻) * 1000.0)
        ok, f = cap.read(); cap.release()
        return f if ok else None
    except Exception:
        return None


def _crop(img, 枠):
    import cv2
    h, w = img.shape[:2]
    img = img.copy()
    if 枠 is not None:
        x0, y0, x1, y1 = [int(round(v)) for v in 枠]
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 255), 3)
        mw, mh = max(int((x1 - x0) * 0.5), 40), max(int((y1 - y0) * 0.5), 40)   # まわりを少し広く
        a, b = max(0, x0 - mw), max(0, y0 - mh)
        c, d = min(w, x1 + mw), min(h, y1 + mh)
        if c - a > 4 and d - b > 4: img = img[b:d, a:c]
    h, w = img.shape[:2]
    s = 画像の長辺 / max(h, w)
    if s < 1: img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return img


def record(work, 段階, 種類, *, 分類="おかしな所", 時刻=None, 名前=None, 値=None, 画像=None, 枠=None,
           AI=None, 利用者=None, メモ=None, once=False):
    """1件追記して、その記録（dict）を返す。
    画像: BGR の numpy 画像。None で 時刻 があれば動画からそのコマを読む（読めなければ画像なし）。False なら画像を付けない。
    once=True: 段階・種類・名前・時刻が同じ記録がすでにあれば書かず、その記録を返す。"""
    if 分類 not in 分類一覧: raise ValueError(f"分類は {分類一覧} のどれか: {分類}")
    old = read(work)
    if once:
        for r in old:
            if (r.get("段階"), r.get("種類"), r.get("名前"), r.get("時刻")) == (段階, 種類, 名前, 時刻): return r
    d = datetime.datetime.now()
    rid = f"{d:%Y%m%d-%H%M%S}-{len(old) + 1:03d}"
    img = 画像
    if img is None and 時刻 is not None: img = video_frame(work, 時刻)
    rel = None
    if img is not None and img is not False:
        try:
            import cv2
            out = _crop(img, 枠)
            (work.dir / 画像の場所).mkdir(exist_ok=True)
            ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                rel = f"{画像の場所}/{rid}.jpg"; (work.dir / rel).write_bytes(buf.tobytes())
        except Exception:
            rel = None
    rec = {"id": rid, "日時": now(), "曲": work.song, "段階": 段階, "分類": 分類, "種類": 種類,
           "時刻": None if 時刻 is None else round(float(時刻), 2), "名前": 名前, "値": 値,
           "AI": AI, "利用者": 利用者, "メモ": メモ, "画像": rel}
    with open(work.path(ファイル名), "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    return rec
