"""Linux と Windows のどちらでも同じように動かすための共通部品。

- open … 文字コードを UTF-8、改行を LF に固定した open（Windows の既定の文字コードで日本語が壊れないように）
- font(大きさ) … 日本語フォントを探して返す
- emoji_font() … カラー絵文字フォントを探して返す（見つからなければ None）
"""
import builtins, functools, os
from PIL import ImageFont

open = functools.partial(builtins.open, encoding="utf-8", newline="\n")

_CJK = [
    os.environ.get("CJK_FONT", ""),
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",   # Arch Linux
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/YuGothM.ttc",                         # Windows: 游ゴシック
    "C:/Windows/Fonts/meiryo.ttc",                          # Windows: メイリオ
    "C:/Windows/Fonts/msgothic.ttc",
]
_EMOJI = [
    os.environ.get("EMOJI_FONT", ""),
    "/usr/share/fonts/noto/NotoColorEmoji.ttf",             # Arch Linux（大きさ109のみ）
    "C:/Windows/Fonts/seguiemj.ttf",                        # Windows: Segoe UI Emoji
]


def _first(paths):
    for p in paths:
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError("フォントが見つかりません。環境変数 CJK_FONT / EMOJI_FONT でフォントの場所を指定してください: " + ", ".join(x for x in paths if x))


def font(size):
    return ImageFont.truetype(_first(_CJK), size, index=0)


def emoji_font(size=109):
    try:
        return ImageFont.truetype(_first(_EMOJI), size)
    except (FileNotFoundError, OSError):
        return None


def gpu_ready():
    """onnxruntime（rtmlib など）で GPU を使えるようにする。CUDA 13 と cuDNN の部品は pip の nvidia-* に入っているが、
    onnxruntime がその場所を探さないので CPU に落ちていた（2026-12-05）。preload_dlls で先に読み込む。Linux など無い所では何もしない"""
    try:
        import onnxruntime as _ort
        if hasattr(_ort, "preload_dlls"):
            _ort.preload_dlls()
    except Exception:
        pass
