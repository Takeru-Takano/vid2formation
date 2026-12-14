"""人の見分け（再識別）の部品。YoutuReID（OpenCV 公式 opencv_zoo、Apache 2.0）で、人の四角の見た目を 768個の数の並び（特徴）にする。
同じ人なら特徴が似て、別の人なら違う。似ている度合いはコサイン類似度（-1〜1、1 に近いほど同じ人らしい）。

モデル: ../models/person_reid_youtu_2021nov.onnx（約107MB、Git に入れない）。OpenCV は日本語を含むパスのモデルを読めないので、
英字だけの場所に置いている。無ければ次で入れ直せる（2026-12-04 に入れた。sha256 0579683334d4…f580d）:
  curl -L -o models/person_reid_youtu_2021nov.onnx https://github.com/opencv/opencv_zoo/raw/main/models/person_reid_youtureid/person_reid_youtu_2021nov.onnx

    from 人の見分け import ReID
    R = ReID()
    f = R.feature(frame_bgr, [x0, y0, x1, y1])   # 1人分の特徴（長さ 768、長さ 1 にそろえてある）
    F = R.features(frame_bgr, [box1, box2, ...])  # まとめて
    R.sim(f, g)                                   # 似ている度合い
"""
from pathlib import Path
import cv2
import numpy as np

MODEL = Path(__file__).resolve().parent.parent / "models" / "person_reid_youtu_2021nov.onnx"
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])  # opencv_zoo の youtureid.py と同じ前処理


class ReID:
    def __init__(self, model=MODEL, gpu=True):
        if not Path(model).exists():
            raise FileNotFoundError(f"人の見分けのモデルがありません: {model}（このファイルの説明の curl で入れる）")
        # 2026-12-05 使用者「GPU に移せるものはすべて移す」: onnxruntime の GPU で動かす。使えなければ OpenCV（CPU）
        self.sess = None
        if gpu:
            try:
                from common import gpu_ready
                gpu_ready()
                import onnxruntime as ort
                self.sess = ort.InferenceSession(str(model), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
                if "CUDAExecutionProvider" not in self.sess.get_providers():
                    self.sess = None
                else:
                    self.inp = self.sess.get_inputs()[0].name
            except Exception:
                self.sess = None
        self.device = "GPU" if self.sess is not None else "CPU"
        if self.sess is None:
            self.net = cv2.dnn.readNet(str(model))

    def _crop(self, img, b):
        h, w = img.shape[:2]
        x0, y0, x1, y1 = [int(round(v)) for v in b]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 - x0 < 4 or y1 - y0 < 8: return None
        c = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        c = cv2.resize(c, (128, 256)).astype(np.float32) / 255.0
        return ((c - MEAN) / STD).transpose(2, 0, 1).astype(np.float32)

    def features(self, img, boxes):
        """四角ごとの特徴（作れない四角は None）"""
        crops = [self._crop(img, b) for b in boxes]
        ok = [i for i, c in enumerate(crops) if c is not None]
        out = [None] * len(boxes)
        if ok:
            X = np.stack([crops[i] for i in ok])
            if self.sess is not None:
                F = self.sess.run(None, {self.inp: X})[0].reshape(len(ok), -1)  # まとめて計算する
            else:
                self.net.setInput(X)
                F = self.net.forward().reshape(len(ok), -1)
            F /= np.linalg.norm(F, axis=1, keepdims=True) + 1e-9
            for i, f in zip(ok, F): out[i] = f
        return out

    def feature(self, img, box):
        return self.features(img, [box])[0]

    @staticmethod
    def sim(f, g):
        return None if f is None or g is None else float(np.dot(f, g))
