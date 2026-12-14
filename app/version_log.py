#!/usr/bin/env python3
"""フォーメーション JSON の版を履歴フォルダに記録する。

履歴/<ファイル名>/AI編集後/   … AI（Claude）が編集した後の版
履歴/<ファイル名>/人間編集後/ … 人が編集画面で編集した後の版
履歴/<ファイル名>/履歴.md     … いつ・誰が・何をしたかの一覧（新しい順に追記）

使い方:
  python3 version_log.py 記録するファイル.json AI|人間 "変更内容のメモ" [--name 本体ファイル名] [--time 2026-12-02T09:52]
  --name を省くと、記録するファイル名を本体名として扱う。
"""
import argparse, datetime, json, re, shutil
from pathlib import Path
from common import open  # Windows でも UTF-8 で読み書きする

ap = argparse.ArgumentParser()
ap.add_argument("file"); ap.add_argument("who", choices=["AI", "人間"]); ap.add_argument("note")
ap.add_argument("--name", help="本体ファイル名（例: sample_song_反転_フォーメーション.json）")
ap.add_argument("--time", help="記録時刻（省略時はファイルの更新時刻）")
a = ap.parse_args()

src = Path(a.file).resolve()
json.load(open(src))  # 壊れたJSONを記録しないよう確認
base = Path(a.name).stem if a.name else src.stem
root = Path(__file__).resolve().parent.parent / "projects" / "_history" / base
sub = root / ("AI編集後" if a.who == "AI" else "人間編集後")
sub.mkdir(parents=True, exist_ok=True)
ts = datetime.datetime.fromisoformat(a.time) if a.time else datetime.datetime.fromtimestamp(src.stat().st_mtime)
memo = re.sub(r'[\\/:*?"<>|\s]+', "_", a.note)[:40]
dst = sub / f"{ts:%Y-%m-%d_%H%M%S}_{memo}.json"
shutil.copy2(src, dst)

log = root / "履歴.md"
head = f"# {base} の編集履歴\n\n| 日時 | 編集者 | 内容 | ファイル |\n|---|---|---|---|\n"
rows = log.read_text(encoding="utf-8").split("|---|---|---|---|\n", 1)[1] if log.exists() else ""
row = f"| {ts:%Y-%m-%d %H:%M:%S} | {a.who} | {a.note} | {dst.relative_to(root).as_posix()} |\n"
lines = sorted([l for l in (rows + row).splitlines(keepends=True) if l.strip()], reverse=True)
log.write_bytes((head + "".join(lines)).encode("utf-8"))
print("記録しました:", dst)
