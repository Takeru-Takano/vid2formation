"""髪の色と靴の色（2026-12-05 使用者「髪色と靴の色を足して試します」）。
見分けAI（YoutuReID）は服で見分けるので、同じ服（白い上着・黒いズボン）のmember_d・member_b・member_kを分けられない。
髪（member_d 茶色がかった灰色・member_b 金・member_k 青）と靴（member_d 黒・member_b 白っぽい・member_k 白黒）で補う。

体の点（Halpe26）から場所を決める:
  髪: 頭のてっぺん(17)〜目・耳(1〜4)の高さ。顔の肌が入らないように、目・耳の高さの少し上で切る。
      顔が見えない（後ろ向き）ときは、頭のてっぺん〜首(18)の上 45%（後ろ頭はほぼ髪）。
  靴: 左右の足ごとに、足首(15,16)・つま先(20〜23)・かかと(24,25)を囲み、少し広げる。
色の表し方: HSV の 3次元ヒストグラム（H 9 × S 4 × V 6、body_features.py の頭と同じ）。似ている度合いはバタチャリヤ距離から 1 − 距離。
  from 髪と靴の色 import hair, shoes, sim
"""
import cv2, numpy as np

BINS = [9, 4, 6]


def _hist(px):
    """px: (N,3) の BGR の画素 → 正規化した HSV ヒストグラム（216）。少なすぎれば None"""
    if px is None or len(px) < 30: return None
    hsv = cv2.cvtColor(px.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, BINS, [0, 180, 0, 256, 0, 256]).ravel()
    return (h / h.sum()).astype(np.float32)


def _region(img, x0, y0, x1, y1):
    H, W = img.shape[:2]
    a, b, c, d = int(max(0, y0)), int(min(H, y1)), int(max(0, x0)), int(min(W, x1))
    if b - a < 3 or d - c < 3: return None
    return img[a:b, c:d].reshape(-1, 3)


def hair(img, kp, conf=0.4):
    k = np.asarray(kp, float)
    if k[17, 2] < conf or k[18, 2] < conf: return None
    top, neck = k[17, :2], k[18, :2]
    L = neck[1] - top[1]
    if L < 10: return None
    face = [j for j in (1, 2, 3, 4) if k[j, 2] >= conf]
    if face:
        bottom = min(k[j, 1] for j in face) - 0.05 * L   # 目・耳の少し上（肌を入れない）
        xs = [k[j, 0] for j in face] + [top[0]]
        xc = float(np.mean(xs)); hw = max(0.45 * L, (max(xs) - min(xs)) / 2 + 0.15 * L)
    else:
        bottom = top[1] + 0.45 * L; xc = top[0]; hw = 0.45 * L
    if bottom - top[1] < 4: return None
    return _hist(_region(img, xc - hw, top[1] - 0.05 * L, xc + hw, bottom))


FEET = [(15, 20, 22, 24), (16, 21, 23, 25)]  # 左足・右足（足首・親指・小指・かかと）


def shoes(img, kp, conf=0.3):
    k = np.asarray(kp, float); px = []
    for f in FEET:
        p = [k[j, :2] for j in f if k[j, 2] >= conf]
        if len(p) < 2: continue
        p = np.array(p); x0, y0 = p.min(0); x1, y1 = p.max(0)
        s = max(x1 - x0, y1 - y0, 8.0); m = 0.25 * s
        r = _region(img, x0 - m, y0 - 0.1 * s, x1 + m, y1 + m)
        if r is not None: px.append(r)
    return _hist(np.concatenate(px)) if px else None


def sim(a, b):
    """1 − バタチャリヤ距離（0〜1、大きいほど似ている）。どちらかが無ければ None"""
    if a is None or b is None: return None
    return 1.0 - float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))
