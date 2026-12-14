#!/usr/bin/env python3
"""vid2formation モデル自動ダウンロード＆環境診断スクリプト。

Python 標準ライブラリのみで動作します。
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

YOUTUREID_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "person_reid_youtureid/person_reid_youtu_2021nov.onnx"
)
YOUTUREID_PATH = MODELS_DIR / "person_reid_youtu_2021nov.onnx"
YOUTUREID_SHA256_PREFIX = "0579683334d4"

YOLOX_URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
    "onnx_sdk/yolox_x_8xb8-300e_humanart-a39d44ed.zip"
)
YOLOX_DIR = MODELS_DIR / "yolox_x"
YOLOX_ONNX_PATH = (
    YOLOX_DIR
    / "20230928"
    / "yolox_onnx"
    / "yolox_x_8xb8-300e_humanart-a39d44ed"
    / "end2end.onnx"
)

SAMURAI_REPO_URL = "https://github.com/yangchris11/samurai.git"
SAMURAI_DIR = MODELS_DIR / "samurai"
SAM2_CKPT_URL = (
    "https://dl.fbaipublicfiles.com/segment_anything_2/092824/"
    "sam2.1_hiera_base_plus.pt"
)
SAM2_CKPT_PATH = SAMURAI_DIR / "sam2" / "checkpoints" / "sam2.1_hiera_base_plus.pt"


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _format_size(num_bytes: int) -> str:
    mib = num_bytes / (1024 * 1024)
    return f"{mib:.1f} MiB ({num_bytes:,} bytes)"


def _download_file(url: str, dest: Path, label: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    print(f"[ダウンロード] {label}")
    print(f"  URL : {url}")
    print(f"  保存先: {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "vid2formation-setup/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out:
            total = resp.headers.get("Content-Length")
            total_bytes = int(total) if total and total.isdigit() else None
            downloaded = 0
            next_report = 0
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if total_bytes:
                    pct = int(downloaded * 100 / total_bytes)
                    if pct >= next_report:
                        print(f"  進捗: {pct}% ({_format_size(downloaded)})", end="\r")
                        next_report = pct + 10
        if total_bytes:
            print()
        tmp_path.replace(dest)
        print(f"  完了: {_format_size(dest.stat().st_size)}")
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _check_command(cmd: str) -> tuple[bool, str]:
    exe = shutil.which(cmd)
    if not exe:
        return False, "PATH 上に見つかりません"
    try:
        proc = subprocess.run(
            [exe, "-version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        first_line = (proc.stdout or proc.stderr or "").splitlines()
        summary = first_line[0].strip() if first_line else exe
        if proc.returncode == 0:
            return True, summary
        return False, f"終了コード {proc.returncode}: {summary}"
    except Exception as exc:
        return False, str(exc)


def check_environment() -> None:
    """ネットワーク通信を行わずにモデルと外部ツールの状態を診断表示する。"""
    print("=== vid2formation 環境診断 (--check) ===")
    print(f"プロジェクトルート: {ROOT}")
    print()

    print("[1] 標準モデル")
    if YOUTUREID_PATH.is_file():
        size = YOUTUREID_PATH.stat().st_size
        digest = _sha256_file(YOUTUREID_PATH)
        ok_hash = digest.startswith(YOUTUREID_SHA256_PREFIX)
        status = "OK" if (size > 0 and ok_hash) else "警告 (ハッシュ不一致または空)"
        print(f"  - YoutuReID : {status} | {_format_size(size)} | sha256={digest[:12]}...")
    else:
        print(f"  - YoutuReID : 未配置 ({YOUTUREID_PATH})")

    if YOLOX_ONNX_PATH.is_file():
        size = YOLOX_ONNX_PATH.stat().st_size
        status = "OK" if size > 0 else "警告 (空ファイル)"
        print(f"  - YOLOX-x   : {status} | {_format_size(size)} | {YOLOX_ONNX_PATH}")
    else:
        print(f"  - YOLOX-x   : 未配置 ({YOLOX_ONNX_PATH})")

    print("  - RTMPose-x Halpe26 : rtmlib が初回推論時に自動取得します（手動配置不要）")
    print()

    print("[2] 高精度追跡モード (任意: SAMURAI / SAM 2)")
    samurai_ok = SAMURAI_DIR.is_dir()
    print(f"  - SAMURAI リポジトリ : {'あり' if samurai_ok else '未配置'} ({SAMURAI_DIR})")
    if SAM2_CKPT_PATH.is_file():
        size = SAM2_CKPT_PATH.stat().st_size
        print(f"  - sam2.1_hiera_base_plus.pt : OK | {_format_size(size)}")
    else:
        print(f"  - sam2.1_hiera_base_plus.pt : 未配置 ({SAM2_CKPT_PATH})")
    print()

    print("[3] 外部ツール (FFmpeg)")
    ffmpeg_ok, ffmpeg_info = _check_command("ffmpeg")
    ffprobe_ok, ffprobe_info = _check_command("ffprobe")
    print(f"  - ffmpeg  : {'OK' if ffmpeg_ok else '未導入'} | {ffmpeg_info}")
    print(f"  - ffprobe : {'OK' if ffprobe_ok else '未導入'} | {ffprobe_info}")
    if not (ffmpeg_ok and ffprobe_ok):
        print()
        print("  [案内] FFmpeg が見つからない場合の導入例:")
        print("    Windows : winget install Gyan.FFmpeg")
        print("    macOS   : brew install ffmpeg")
        print("    Ubuntu  : sudo apt install ffmpeg")


def setup_youtureid() -> None:
    if YOUTUREID_PATH.is_file():
        digest = _sha256_file(YOUTUREID_PATH)
        if YOUTUREID_PATH.stat().st_size > 0 and digest.startswith(YOUTUREID_SHA256_PREFIX):
            print(
                f"[OK] YoutuReID は配置済みです "
                f"({_format_size(YOUTUREID_PATH.stat().st_size)}, sha256={digest[:12]}...)"
            )
            return
        print("[再取得] 既存の YoutuReID のサイズまたは SHA256 が一致しないため再ダウンロードします。")

    _download_file(YOUTUREID_URL, YOUTUREID_PATH, "YoutuReID (person_reid_youtu_2021nov.onnx)")
    digest = _sha256_file(YOUTUREID_PATH)
    if not digest.startswith(YOUTUREID_SHA256_PREFIX):
        raise RuntimeError(
            f"YoutuReID の SHA256 先頭が一致しません: "
            f"期待={YOUTUREID_SHA256_PREFIX}..., 実際={digest[:12]}..."
        )
    print(f"[検証OK] YoutuReID sha256={digest[:12]}...")


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (dest_dir / member.filename).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise RuntimeError(f"不正な zip エントリを検出しました: {member.filename}")
        zf.extractall(dest_dir)


def setup_yolox() -> None:
    if YOLOX_ONNX_PATH.is_file() and YOLOX_ONNX_PATH.stat().st_size > 0:
        print(
            f"[OK] YOLOX-x HumanArt は配置済みです "
            f"({_format_size(YOLOX_ONNX_PATH.stat().st_size)})"
        )
        return

    YOLOX_DIR.mkdir(parents=True, exist_ok=True)
    tmp_zip = YOLOX_DIR / "_yolox_tmp.zip"
    tmp_extract = YOLOX_DIR / "_tmp_extract"
    try:
        _download_file(YOLOX_URL, tmp_zip, "YOLOX-x HumanArt (zip)")
        if tmp_extract.exists():
            shutil.rmtree(tmp_extract)
        tmp_extract.mkdir(parents=True, exist_ok=True)
        print(f"[展開] {tmp_zip} -> {YOLOX_DIR}")
        _safe_extract_zip(tmp_zip, tmp_extract)

        # 展開結果に目的の相対パスが含まれていればそのまま採用し、
        # 異なる階層構造であっても end2end.onnx を安全な定位置へ配置する。
        expected_rel = YOLOX_ONNX_PATH.relative_to(YOLOX_DIR)
        candidate = tmp_extract / expected_rel
        if candidate.is_file():
            YOLOX_ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
            for item in tmp_extract.iterdir():
                dst = YOLOX_DIR / item.name
                if dst.exists():
                    if dst.is_dir():
                        shutil.rmtree(dst)
                    else:
                        dst.unlink()
                shutil.move(str(item), str(dst))
        else:
            found = sorted(tmp_extract.rglob("end2end.onnx"))
            if not found:
                found = sorted(tmp_extract.rglob("*.onnx"))
            if not found:
                raise RuntimeError("YOLOX zip 内に ONNX モデルが見つかりませんでした。")
            src_dir = found[0].parent
            YOLOX_ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
            for item in src_dir.iterdir():
                dst = YOLOX_ONNX_PATH.parent / item.name
                if dst.exists():
                    if dst.is_dir():
                        shutil.rmtree(dst)
                    else:
                        dst.unlink()
                shutil.move(str(item), str(dst))
            if not YOLOX_ONNX_PATH.is_file() and found[0].name != "end2end.onnx":
                shutil.move(str(YOLOX_ONNX_PATH.parent / found[0].name), str(YOLOX_ONNX_PATH))

        if not YOLOX_ONNX_PATH.is_file():
            raise RuntimeError(f"YOLOX の配置に失敗しました: {YOLOX_ONNX_PATH}")
        print(f"[配置OK] {YOLOX_ONNX_PATH} ({_format_size(YOLOX_ONNX_PATH.stat().st_size)})")
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink(missing_ok=True)
        if tmp_extract.exists():
            shutil.rmtree(tmp_extract, ignore_errors=True)


def setup_samurai() -> None:
    print()
    print("=== 高精度追跡モード (SAMURAI / SAM 2) のセットアップ ===")
    if not SAMURAI_DIR.is_dir():
        git_exe = shutil.which("git")
        if git_exe:
            print(f"[git clone] {SAMURAI_REPO_URL} -> {SAMURAI_DIR}")
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            proc = subprocess.run(
                [git_exe, "clone", SAMURAI_REPO_URL, str(SAMURAI_DIR)],
                check=False,
            )
            if proc.returncode != 0:
                print(
                    "[警告] git clone に失敗しました。手動で次を実行してください:\n"
                    f"  git clone {SAMURAI_REPO_URL} {SAMURAI_DIR}"
                )
        else:
            print(
                "[案内] git コマンドが見つかりません。SAMURAI を手動で取得してください:\n"
                f"  git clone {SAMURAI_REPO_URL} {SAMURAI_DIR}"
            )
    else:
        print(f"[OK] SAMURAI リポジトリは配置済みです ({SAMURAI_DIR})")

    if SAM2_CKPT_PATH.is_file() and SAM2_CKPT_PATH.stat().st_size > 0:
        print(
            f"[OK] sam2.1_hiera_base_plus.pt は配置済みです "
            f"({_format_size(SAM2_CKPT_PATH.stat().st_size)})"
        )
    else:
        _download_file(SAM2_CKPT_URL, SAM2_CKPT_PATH, "SAM 2.1 Hiera Base+ チェックポイント")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="vid2formation 用モデル取得・環境診断スクリプト"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="ネットワーク通信を行わず、現在のモデルと FFmpeg の状態だけ診断します。",
    )
    parser.add_argument(
        "--with-samurai",
        action="store_true",
        help="任意の高精度追跡モード (SAMURAI / SAM 2) のモデルとコードも取得します。",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    args = parse_args(argv)

    if args.check:
        check_environment()
        return 0

    print("=== vid2formation モデルセットアップ ===")
    setup_youtureid()
    setup_yolox()
    print("[案内] RTMPose-x Halpe26 は rtmlib により初回推論時に自動取得されます。")

    if args.with_samurai:
        setup_samurai()

    print()
    print("=== FFmpeg 環境確認 ===")
    ffmpeg_ok, ffmpeg_info = _check_command("ffmpeg")
    ffprobe_ok, ffprobe_info = _check_command("ffprobe")
    print(f"  - ffmpeg  : {'OK' if ffmpeg_ok else '未導入'} | {ffmpeg_info}")
    print(f"  - ffprobe : {'OK' if ffprobe_ok else '未導入'} | {ffprobe_info}")
    if not (ffmpeg_ok and ffprobe_ok):
        print("  [案内] FFmpeg が見つかりません。以下などで導入してください:")
        print("    winget install Gyan.FFmpeg")

    print()
    print("セットアップが完了しました。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
