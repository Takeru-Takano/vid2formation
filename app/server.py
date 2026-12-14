#!/usr/bin/env python3
"""フォーメーション編集画面の確認用サーバー（このパソコンの中だけで使う）。

- ~/ビデオ/ダンス動画 をそのまま公開する（ふだんは 127.0.0.1 のみ。外からは見えない）
- --lan を付けると、同じ Wi-Fi の iPad などからも開ける（家の中のネットワーク＝プライベートな IP からだけ受け付ける）
- 動画の途中への移動（Range 要求）に対応する
- 編集画面の「保存」を受け取り、app/ の本体 JSON を上書きし、版を 履歴/…/人間編集後 に記録する

使い方: python3 server.py [--port 8765] [--lan]
開く:   http://127.0.0.1:8765/ （編集画面へ移る）。--lan のときは表示される http://192.168.…:8765/ を iPad で開く
"""
import threading
import argparse, datetime, ipaddress, json, os, re, socket, subprocess, sys, urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TOOLS = Path(__file__).resolve().parent          # app/
ROOT = TOOLS.parent                              # ダンス動画/
NAME_OK = re.compile(r"^[^/\\\0]+\.json$")
PAGE = "/web/index.html"
SEISAKU = TOOLS / "pipeline"                          # 製品（作品ごとに作る道具。2026-12-05）
SAVE_OK = re.compile(r"^(?:[^/\\.:][^/\\:]*の答え|床の調整)\.json$")  # 画面から書けるのは答えと床の調整だけ
JOBS = {}                                        # 曲 → 動いている処理（subprocess.Popen）


def _work_dir(song):
    if not song or "/" in song or "\\" in song or song.startswith("."): raise ValueError("曲の名前が正しくありません")
    return ROOT / "projects" / song


def _read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return default


JOB_LOCK = threading.Lock()  # 押した 2 回がほぼ同時に届いても 1 本だけ始める

def job_running(song):
    """この曲の処理が動いているか（画面のボタンで始めた処理・コマンドで始めた処理のどちらも。作品.running_job の PID で見る）"""
    if JOBS.get(song) is not None and JOBS[song].poll() is None: return True
    sys.path.insert(0, str(SEISAKU))
    import project
    return project.running_job(_work_dir(song)) is not None


def start_job(song, job, args=()):
    """pipeline/<job>.py を裏で動かす（1つの作品で同時に1つまで。2026-12-09 コマンドで動いている処理も見る）"""
    with JOB_LOCK:
        return _start_job(song, job, args)


def _start_job(song, job, args=()):
    if not re.match(r"^[^/\\.][^/\\]*$", job) or not (SEISAKU / f"{job}.py").exists(): raise ValueError("処理の名前が正しくありません")
    old = JOBS.get(song)
    if (old is not None and old.poll() is None) or job_running(song): raise ValueError("この作品では、ほかの処理が動いています（終わってから押してください）")
    d = _work_dir(song); d.mkdir(parents=True, exist_ok=True)
    log = open(d / "処理の出力.txt", "ab")
    JOBS[song] = subprocess.Popen([sys.executable, str(SEISAKU / f"{job}.py"), *args], cwd=str(SEISAKU), stdout=log, stderr=subprocess.STDOUT,
                                  env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
    return JOBS[song].pid


def private(ip):
    """家の中のネットワーク（と Tailscale の 100.64/10）からの接続か"""
    try:
        a = ipaddress.ip_address(ip.split("%")[0])
        if a.version == 6 and a.ipv4_mapped: a = a.ipv4_mapped
        return a.is_private or a.is_loopback or a in ipaddress.ip_network("100.64.0.0/10")
    except ValueError:
        return False


def lan_ips():
    """このパソコンの家の中の IP（iPad で開く URL を出すため）"""
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(("192.168.0.1", 9)); ips.add(s.getsockname()[0]); s.close()
    except OSError:
        pass
    try:
        for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET): ips.add(i[4][0])
    except OSError:
        pass
    return sorted(i for i in ips if private(i) and not i.startswith("127."))


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(ROOT), **k)

    def setup(self):
        super().setup()
        self.allowed = private(self.client_address[0])

    def _json(self, obj, code=200):
        out = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code); self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

    @staticmethod
    def _running(song):
        return job_running(song)

    def _api_get(self, path, q):
        """製品の API（読むだけ）"""
        sys.path.insert(0, str(SEISAKU))
        import project
        if path == "/api/songs":
            return {"曲": project.songs(), "作品": project.works(), "名前の候補": project.DEFAULT_NAMES}
        song = q.get("work", [""])[0]; d = _work_dir(song)
        if path == "/api/work":
            return {"設定": _read_json(d / "設定.json", {}), "処理": _read_json(d / "処理.json", {}),
                    "動いている": self._running(song),
                    "かかった時間": (_read_json(d / "かかった時間.json", {}) or {}).get("記録", [])}
        if path == "/api/records":
            p = d / "記録.jsonl"
            return {"記録": [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []}
        if path == "/api/clash":
            import clash_check
            gs = [x for x in (q.get("groups", [""])[0]).split(",") if x.strip()]
            return clash_check.clash_info(song, name=q.get("name", [None])[0], groups=gs or None)
        raise FileNotFoundError(path)

    def do_GET(self):
        if not self.allowed: self.send_error(403); return
        u = urllib.parse.urlparse(self.path)
        if u.path == "/api/clash/frame":
            try:
                sys.path.insert(0, str(SEISAKU))
                import clash_check
                q = urllib.parse.parse_qs(u.query)
                song = q.get("work", [""])[0]
                _work_dir(song)
                k = int(q.get("k", ["-1"])[0])
                gs = [x for x in (q.get("groups", [""])[0]).split(",") if x.strip()]
                name = q.get("name", [""])[0]
                crop_raw = q.get("crop", [""])[0]
                crop_gid = int(crop_raw) if crop_raw.strip() else None
                max_w = int(q.get("w", ["1280"])[0])
                draw_boxes = q.get("box", ["1"])[0] not in ("0", "false", "False")
                raw = clash_check.render_clash_frame(song, k, groups=gs or None, name=name, crop_gid=crop_gid, max_w=max_w, draw_boxes=draw_boxes)
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except Exception as e:
                self._json({"ok": False, "error": str(e)}, 400)
            return
        if u.path == "/api/photo/plain":
            try:
                if str(SEISAKU) not in sys.path:
                    sys.path.insert(0, str(SEISAKU))
                import clash_check
                q = urllib.parse.parse_qs(u.query)
                song = q.get("work", [""])[0]
                _work_dir(song)
                k = int(q.get("k", ["-1"])[0])
                box_raw = [x.strip() for x in q.get("box", [""])[0].split(",") if x.strip()]
                if len(box_raw) != 4:
                    raise ValueError("box はカンマ区切り4数値（x0,y0,x1,y1）で指定してください")
                box = [float(x) for x in box_raw]
                mode = q.get("mode", ["check"])[0]
                j_raw = q.get("j", [""])[0]
                j = int(j_raw) if j_raw.strip() else None
                overlay = q.get("overlay", ["0"])[0] not in ("0", "false", "False")
                raw = clash_check.render_plain_photo(song, k, box, mode=mode, j=j, overlay=overlay)
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except Exception as e:
                self._json({"ok": False, "error": str(e)}, 400)
            return
        if u.path.startswith("/api/"):
            try:
                self._json(self._api_get(u.path, urllib.parse.parse_qs(u.query)))
            except FileNotFoundError:
                self.send_error(404)
            except Exception as e:
                self._json({"ok": False, "error": str(e)}, 400)
            return
        if self.path.split("?")[0] in ("/", "/index.html"):  # iPad で打ちやすいように、短い URL から編集画面へ移る
            self.send_response(302); self.send_header("Location", urllib.parse.quote(PAGE)); self.end_headers(); return
        super().do_GET()

    def do_HEAD(self):
        if not self.allowed: self.send_error(403); return
        super().do_HEAD()

    def end_headers(self):
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")  # 直したファイルをすぐ読めるように
        super().end_headers()

    # --- 動画の途中への移動（Range）に対応 ---
    def send_head(self):
        rng = self.headers.get("Range")
        path = self.translate_path(self.path)
        if not rng or os.path.isdir(path) or not os.path.exists(path):
            return super().send_head()
        m = re.match(r"bytes=(\d*)-(\d*)$", rng.strip())
        size = os.path.getsize(path)
        if not m:
            return super().send_head()
        s, e = m.group(1), m.group(2)
        if s == "":
            start, end = max(0, size - int(e)), size - 1
        else:
            start, end = int(s), (int(e) if e else size - 1)
        end = min(end, size - 1)
        if start > end:
            self.send_error(416); return None
        f = open(path, "rb"); f.seek(start)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        self._remain = end - start + 1
        return f

    def copyfile(self, src, dst):
        n = getattr(self, "_remain", None)
        if n is None:
            return super().copyfile(src, dst)
        while n > 0:
            b = src.read(min(1 << 16, n))
            if not b:
                break
            dst.write(b); n -= len(b)
        self._remain = None

    # --- 保存 ---
    def do_POST(self):
        if not self.allowed: self.send_error(403); return
        if self.path.split("?")[0] == "/api/log":  # 編集画面で起きたエラーを、この窓に出す（iPad の原因調べ）
            try:
                j = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 20000)).decode("utf-8"))
                print(f"[画面のエラー] {self.client_address[0]} {j.get('w')}x{j.get('h')} {j.get('msg')} / {j.get('ua')}", flush=True)
            except Exception:
                pass
            self.send_response(204); self.end_headers(); return
        path = self.path.split("?")[0]
        if path in ("/api/work/create", "/api/job", "/api/report", "/api/work/save", "/api/clash/fix", "/api/clash/fix-bulk"):
            try:
                j = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 5000000)).decode("utf-8"))
                if path == "/api/work/save":  # 画面の答え（登録・確かめ・床の調整）を作品のフォルダに書く。前の版は 履歴/ に残す
                    name = j.get("name", "")
                    if not (SAVE_OK.match(name)): raise ValueError("保存できない名前です: " + name)
                    d = _work_dir(j["work"])
                    if not (d / "設定.json").exists(): raise ValueError("作品がありません")
                    p = d / name
                    if p.exists():
                        h = d / "履歴"; h.mkdir(exist_ok=True)
                        p.replace(h / f"{p.stem}_{datetime.datetime.now():%Y%m%d-%H%M%S}{p.suffix}")
                    tmp = p.with_suffix(".json.tmp"); tmp.write_text(json.dumps(j["data"], ensure_ascii=False, indent=1), encoding="utf-8"); os.replace(tmp, p)
                    res = {"ok": True, "name": name}
                elif path == "/api/work/create":  # 段階0: 素材を選ぶ（反転が要れば ffmpeg で作る）
                    args = ["--song", j["曲"]] + (["--from", "反転前"] if j.get("元") == "反転前" else [])
                    res = {"ok": True, "pid": start_job(j["曲"], "select_media", args)}
                elif path == "/api/job":
                    res = {"ok": True, "pid": start_job(j["work"], j["job"], ["--work", j["work"], *[str(x) for x in j.get("args", [])]])}
                elif path == "/api/clash/fix":
                    work = j.get("work", "")
                    _work_dir(work)
                    if "tid" not in j or j["tid"] is None:
                        raise ValueError("かたまり番号（tid）が指定されていません")
                    if str(SEISAKU) not in sys.path:
                        sys.path.insert(0, str(SEISAKU))
                    import clash_check
                    res = clash_check.fix_track(work, int(j["tid"]), j.get("assign"))
                elif path == "/api/clash/fix-bulk":
                    work = j.get("work", "")
                    _work_dir(work)
                    tids = j.get("tids")
                    if not isinstance(tids, list) or not tids:
                        raise ValueError("かたまりが選ばれていません")
                    if str(SEISAKU) not in sys.path:
                        sys.path.insert(0, str(SEISAKU))
                    import clash_check
                    res = clash_check.fix_tracks_bulk(work, tids, j.get("assign"))
                else:  # 「おかしい」ボタン（利用者の気づき）→ 改善の記録
                    sys.path.insert(0, str(SEISAKU))
                    import project, progress_log
                    w = project.Work(j["work"]) if j.get("work") else None
                    if w is None: raise ValueError("作品が選ばれていません")
                    r = progress_log.record(w, j.get("段階") or "画面", "利用者が押した", 分類="利用者の気づき",
                                         時刻=j.get("時刻"), 名前=j.get("名前"), メモ=j.get("メモ"),
                                         値={"画面": j["画面"]} if j.get("画面") else None)  # 動画・フォーメーション図・両方（2026-12-07）
                    res = {"ok": True, "id": r.get("id")}
                self._json(res)
            except Exception as e:
                self._json({"ok": False, "error": str(e)}, 400)
            return
        if path != "/api/save":
            self.send_error(404); return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))).decode("utf-8"))
            name, text, memo = body["name"], body["text"], (body.get("memo") or "編集画面で保存").strip()
            if not NAME_OK.match(name):
                raise ValueError("ファイル名が正しくありません")
            json.loads(text)  # 壊れた JSON は書かない
            work = body.get("work")
            dst = (_work_dir(work) / name) if work else (TOOLS / name)  # 作品の画面なら作品のフォルダに保存する
            tmp = dst.with_suffix(".json.tmp")
            tmp.write_bytes(text.encode("utf-8")); os.replace(tmp, dst)  # 途中で止まっても本体が壊れないように
            now = datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
            r = subprocess.run([sys.executable, str(TOOLS / "version_log.py"), str(dst), "人間", memo, "--time", now]
                               + (["--name", f"{work}_{Path(name).stem}.json"] if work else []),
                               capture_output=True, text=True, encoding="utf-8", cwd=str(TOOLS),
                               env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
            res = {"ok": True, "path": str(dst), "version": r.stdout.strip().replace("記録しました: ", "")}
            if r.returncode != 0:
                res["warn"] = "版の記録に失敗: " + r.stderr.strip()
            out = json.dumps(res, ensure_ascii=False).encode("utf-8"); code = 200
        except Exception as e:
            out = json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False).encode("utf-8"); code = 400
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers(); self.wfile.write(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--lan", action="store_true", help="同じ Wi-Fi の iPad などからも開けるようにする")
    a = ap.parse_args()
    print(f"このパソコン: http://127.0.0.1:{a.port}/", flush=True)
    if a.lan:
        kind = lambda ip: (0, "同じ Wi-Fi から") if ip.startswith(("192.168.", "10.")) else \
            (1, "Tailscale から（外出先でも）") if ipaddress.ip_address(ip) in ipaddress.ip_network("100.64.0.0/10") else (2, "仮想のつなぎ口かも（たぶん使わない）")
        for ip in sorted(lan_ips(), key=lambda i: kind(i)[0]): print(f"iPad など: http://{ip}:{a.port}/   … {kind(ip)[1]}", flush=True)
        print("（iPad の Safari で開く。Windows に許可を聞かれたら「プライベート ネットワーク」で許可）", flush=True)
    ThreadingHTTPServer(("0.0.0.0" if a.lan else "127.0.0.1", a.port), Handler).serve_forever()
