"""作品（1曲ぶんのフォーメーションづくり）のフォルダと設定を扱う部品（製品 スコープ1、2026-12-05）。

作品のフォルダ: <ルート>/projects/<曲>/
  設定.json       曲・動画・名前の一覧・段階など
  処理.json       いま動いている処理の進み具合（サーバーが画面に出す）
  かかった時間.json  段階ごとの始め・終わり・秒数・読んだコマ数・GPU か CPU か（使用者の方針: 時間を細かく記録する）
  記録.jsonl      改善の記録（progress_log.py）
どの道具も、場所はここから取る（`sample_song_反転_…` のような決め打ちの名前を使わない）。

    from 作品 import Work, songs
    w = Work("sample_song"); w.settings["名前"]; w.path("人.npz")
    with w.timer("人を見つける", 装置="GPU") as tm: ...; tm["コマ数"] = 1878
    w.progress("人を見つける", 35.0, "体の点を出している")
"""
import datetime, json, os, sys, time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent              # app/pipeline/
TOOLS = HERE.parent                                  # app/
ROOT = TOOLS.parent                                  # ダンス動画/
WORKS = ROOT / "projects"
RAW = ROOT / "videos" / "raw"
FLIP = ROOT / "videos" / "flipped"
TRIM = ROOT / "videos" / "trimmed"
VIDEO_EXT = (".mp4", ".mov", ".m4v", ".mkv", ".avi")
sys.path.insert(0, str(TOOLS))
from common import open  # noqa: E402  Windows でも UTF-8 で読み書きする

# --- 二重に動かさない（2026-12-09 使用者「作業が始まっているものは二重起動できない仕組み」） ---
# 処理.json に、その処理のもとの PID（子の処理にも環境変数で受け継ぐ）を書く。終わっていない処理の PID が生きている間は、
# 同じ作品でほかの処理を始めない（コマンドから動かしても、画面のボタンから動かしても）。
JOB_ENV = "DANCE_EDITOR_JOB_PID"


def pid_alive(pid):
    """PID の処理が生きているか（Windows では os.kill(pid, 0) が Ctrl+C を送るので使わない）"""
    try: pid = int(pid)
    except (TypeError, ValueError): return False
    if pid <= 0: return False
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32; h = k.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h: return False
        try:
            code = ctypes.c_ulong(); ok = k.GetExitCodeProcess(h, ctypes.byref(code)); return bool(ok) and code.value == 259  # STILL_ACTIVE
        finally: k.CloseHandle(h)
    try: os.kill(pid, 0); return True
    except ProcessLookupError: return False
    except PermissionError: return True


def running_job(work_dir, mine=None):
    """作品のフォルダで、ほかに動いている処理があればその 処理.json を返す（無ければ None）。mine は自分のもとの PID"""
    try: p = json.loads((Path(work_dir) / "処理.json").read_text(encoding="utf-8"))
    except (OSError, ValueError): return None
    if not p.get("処理") or p.get("終わった") or p.get("エラー"): return None
    if p.get("pid") is not None:
        return p if str(p["pid"]) != str(mine) and pid_alive(p["pid"]) else None
    try: fresh = (datetime.datetime.now() - datetime.datetime.strptime(p.get("更新", ""), "%Y-%m-%d %H:%M:%S")).total_seconds() < 60
    except ValueError: fresh = False
    return p if fresh else None  # PID を書く前の 処理.json は、60 秒以内に更新されていれば動いているとみなす


def json_safe(o):
    """JSON に書けない NaN・無限大を null にする（ブラウザの JSON.parse は NaN を読めない。2026-12-09 sample_song_2 の床.json で画面が真っ暗）"""
    if isinstance(o, float): return o if o == o and o not in (float("inf"), float("-inf")) else None
    if isinstance(o, dict): return {k: json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [json_safe(v) for v in o]
    try:
        import numpy as _np
        if isinstance(o, _np.generic): return json_safe(o.item())
        if isinstance(o, _np.ndarray): return json_safe(o.tolist())
    except ImportError:
        pass
    return o


class JobBusy(RuntimeError):
    pass


# 初期メンバー候補（初期メンバー.json があれば読み込む。登録の画面で候補として出す）
_DEFAULT_NAMES_FILE = HERE / "初期メンバー.json"
if _DEFAULT_NAMES_FILE.exists():
    with open(_DEFAULT_NAMES_FILE) as _f:
        DEFAULT_NAMES = json.load(_f)
else:
    DEFAULT_NAMES = []


def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _song_of_flipped(p: Path):
    s = p.stem
    return s[:-3] if s.endswith("_反転") else s


def songs():
    """素材の一覧: [{曲, 反転前, 反転後, 作品がある}]（パスは ROOT からの相対）"""
    out = {}
    for p in sorted(RAW.glob("*")) if RAW.exists() else []:
        if p.suffix.lower() in VIDEO_EXT: out.setdefault(p.stem, {})["反転前"] = p.relative_to(ROOT).as_posix()
    for p in sorted(FLIP.glob("*")) if FLIP.exists() else []:
        if p.suffix.lower() in VIDEO_EXT: out.setdefault(_song_of_flipped(p), {})["反転後"] = p.relative_to(ROOT).as_posix()
    return [{"曲": k, "反転前": v.get("反転前"), "反転後": v.get("反転後"), "作品がある": (WORKS / k / "設定.json").exists()}
            for k, v in sorted(out.items())]


def works():
    return sorted(p.name for p in WORKS.glob("*") if (p / "設定.json").exists()) if WORKS.exists() else []


class Work:
    def __init__(self, song, create=False):
        self.song = song
        self.dir = WORKS / song
        if create: self.dir.mkdir(parents=True, exist_ok=True)
        elif not (self.dir / "設定.json").exists(): raise FileNotFoundError(f"作品がありません: {self.dir}")
        self.settings = self._load("設定.json", {"曲": song, "作成": now(), "段階": {}})

    # --- ファイル ---
    def path(self, name):
        return self.dir / name

    def _load(self, name, default):
        p = self.path(name)
        if not p.exists(): return default
        try:
            return json.load(open(p))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            if name == "設定.json": raise  # 設定は空とみなして保存すると消えるので、止める（2026-12-06）
            # 2つの処理が同時に書いて末尾に残りが付いたことがある（2026-12-06 処理.json）。止まらずに空とみなす
            print(f"{name} が壊れていたので空とみなす: {e}", file=sys.stderr)
            return default

    def save(self):
        self._write("設定.json", self.settings)

    def _write(self, name, obj):
        p = self.path(name); tmp = p.with_suffix(p.suffix + f".{os.getpid()}.tmp")  # 処理ごとに別の一時ファイル（同時に書いても混ざらない）
        json.dump(json_safe(obj), open(tmp, "w"), ensure_ascii=False, indent=1, allow_nan=False)
        for n_ in range(100):  # 途中で止まっても壊れないように置き換える。Windows では、ほかの処理（画面のサーバーなど）が読んでいる間は
            try:              # 置き換えられない（PermissionError）ので、少し待ってやり直す（2026-12-06 2本並べて回したとき）
                os.replace(tmp, p); return
            except PermissionError:
                if n_ == 99: raise
                time.sleep(0.05)

    @contextmanager
    def _lock(self, name, wait=30.0, stale=120.0):
        """読み・足し・書きの間、ほかの処理が同じファイルを書かないようにする錠（2026-12-06。2つの処理が同時に
        かかった時間.json・処理.json を書くとぶつかって止まった）。同じフォルダの「名前.lock」を os.open(O_CREAT|O_EXCL) で作れた方が持つ。
        持てなければ少し待ってやり直す。stale 秒より古い錠は、落ちた処理が残したものとして取り直す。wait 秒待っても持てなければ錠なしで進む
        （記録のためだけに処理を止めない）"""
        lk = self.path(name + ".lock"); t0 = time.time(); fd = None
        while True:
            try:
                fd = os.open(str(lk), os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); break
            except (FileExistsError, PermissionError):
                try:
                    if time.time() - os.path.getmtime(lk) > stale: os.remove(lk); continue  # 落ちた処理が残した錠
                except OSError: pass
                if time.time() - t0 > wait:
                    print(f"{name} の錠を {wait:.0f}秒待っても持てないので、錠なしで書く", file=sys.stderr); break
                time.sleep(0.02)
        try:
            yield
        finally:
            if fd is not None:
                os.close(fd)
                try: os.remove(lk)
                except OSError: pass

    def video(self):
        """反転後の動画の絶対パス"""
        return ROOT / self.settings["動画"]

    def names(self):
        """登録した名前 [[名前, 絵文字], ...]。まだなら None"""
        return self.settings.get("名前")

    def stage_done(self, stage, **info):
        self.settings.setdefault("段階", {})[stage] = {"済み": now(), **info}; self.save()

    # --- 進み具合（サーバーが画面に出す） ---
    def progress(self, job, pct, msg="", done=False, error=None):
        mine = os.environ.setdefault(JOB_ENV, str(os.getpid()))  # 子の処理（SAMURAI など）は親の PID を受け継ぐ
        with self._lock("処理.json"):  # 読み・足し・書きの間を守る（2本並べて回したとき）
            other = running_job(self.dir, mine)
            if other is not None:
                raise JobBusy(f"この作品では「{other.get('処理')}」がまだ動いています（{other.get('割合')}%、PID {other.get('pid', '?')}）。終わってから始めてください")
            p = self._load("処理.json", {})
            if p.get("処理") != job or (pct <= 0 and not done and not error): p = {}  # 新しい処理・やり直しは開始の時刻から作り直す
            p.update({"処理": job, "割合": round(float(pct), 1), "説明": msg, "更新": now(), "終わった": done, "エラー": error, "pid": int(mine)})
            p.setdefault("開始", now())
            if done or error: p["終わり"] = now()
            self._write("処理.json", p)
        print(f"[{job}] {pct:.0f}% {msg}", flush=True)

    # --- かかった時間 ---
    @contextmanager
    def timer(self, stage, 装置=None, **info):
        rec = {"段階": stage, "始め": now(), "装置": 装置, **info}; t0 = time.time()
        try:
            yield rec
        finally:
            rec["終わり"] = now(); rec["秒数"] = round(time.time() - t0, 1)
            with self._lock("かかった時間.json"):  # 読み・足し・書きの間を守る（2本並べて回したとき）
                log = self._load("かかった時間.json", {"説明": "段階ごとの始め・終わり・秒数・装置（GPU/CPU）・読んだコマ数", "記録": []})
                log["記録"].append(rec); self._write("かかった時間.json", log)
