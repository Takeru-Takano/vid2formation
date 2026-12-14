"""1人追跡で「四角の中の人が見本の人らしいか」を、いくつもの材料で点数にする部品。

    from 見た目の材料 import Materials, kp_for
    M = Materials([(frame_bgr, box, kp or None), ...], use_reid=False)   # 見本を覚える（最大9個）
    s = M.score(frame_bgr, box, kp=None)   # {"色","模様","頭","体","見分けAI"}  大きいほど見本らしい。作れない材料は None
    body_box(kp)                           # 体の点を囲む枠（見本や追跡の四角を体に合わせるとき）
    kp_for(t, box)                         # 体の点が無いとき用: 時刻 t の体の点（sample_song_反転_体の点.npz）から box に一番重なる枠の点

材料（見本のうち一番近いものとの似ている度合い）
  色   上半身(高さ15〜55%・横中央60%)と下半身(55〜95%)の HSV ヒストグラム(H18×S8)の相関。上下の min。（相関, -1〜1）
  模様 上半身を 64×64 のグレーにして、勾配の向きヒストグラム(HOG風、4×4マス×9向き)のコサイン類似度と、
       LBP(8近傍)ヒストグラムの交差の平均。無地かチェックかを見る。（0〜1）
  頭   四角の上15%（体の点があれば頭頂〜首）の HSV 3次元ヒストグラム(H9×S4×V6)の相関。（相関）
  体   体の点(確からしさ0.4以上)から、背の高さに対する肩幅・腰幅・脚の長さ・胴の長さの比。exp(-距離/0.12)。（0〜1、点が足りなければ None）
  見分けAI use_reid=True のときだけ。人の見分け.ReID の特徴のコサイン類似度の最大。
"""
from pathlib import Path
import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
_KP = None


def kp_for(t, box):
    """時刻 t に一番近いコマで box と IoU≥0.5 で一番重なる枠の体の点 (26,3)。なければ None"""
    global _KP
    if _KP is None:
        z = np.load(HERE / "sample_song_反転_体の点.npz")
        _KP = (z["t"], z["kp"], z["box"])
    T, K, B = _KP
    i = int(np.argmin(np.abs(T - t)))
    b = np.asarray(box, float); best, bj = 0.0, None
    for j in range(B.shape[1]):
        c = B[i, j]
        if not np.all(np.isfinite(c)) or c[2] <= c[0]: continue
        iw = min(b[2], c[2]) - max(b[0], c[0]); ih = min(b[3], c[3]) - max(b[1], c[1])
        if iw <= 0 or ih <= 0: continue
        inter = iw * ih
        iou = inter / ((b[2]-b[0])*(b[3]-b[1]) + (c[2]-c[0])*(c[3]-c[1]) - inter)
        if iou > best: best, bj = iou, j
    return K[i, bj].copy() if bj is not None and best >= 0.5 else None


HEAD = [0, 1, 2, 3, 4, 17]  # 鼻・目・耳・頭のてっぺん（Halpe26 の 17）


def body_box(kp, conf=0.3, head_conf=0.5):
    """体の点（Halpe26: 17点＋頭のてっぺん・首・腰の中心・つま先・かかと）を囲む枠。
    頭の点は確からしさ head_conf 以上だけ使う（見本8番では 0.47 の頭の点が後ろの人に付いていた）。
    頭のてっぺんが使えれば、その少し上（帽子の分）を上端に。使えなければ、残りの点の高さの 12% 上を上端にする。"""
    k = np.array(kp); ok = k[:, 2] >= conf
    for j in HEAD:
        if j < len(k): ok[j] = k[j, 2] >= head_conf
    if ok.sum() < 6: return None
    x0, x1 = k[ok, 0].min(), k[ok, 0].max(); y0, y1 = k[ok, 1].min(), k[ok, 1].max()
    has_head = any(j < len(k) and ok[j] for j in HEAD)
    top = y0 - (0.04 if has_head else 0.12) * (y1 - y0)
    h = y1 - top; m = 0.06 * h
    return [float(x0 - m), float(top), float(x1 + m), float(y1 + 0.04 * h)]


def _crop(img, box, fy0, fy1, fx0=0.0, fx1=1.0):
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    a, b = int(round(y0 + bh*fy0)), int(round(y0 + bh*fy1))
    c, d = int(round(x0 + bw*fx0)), int(round(x0 + bw*fx1))
    a, b, c, d = max(0, a), min(h, b), max(0, c), min(w, d)
    if b - a < 3 or d - c < 3: return None
    return img[a:b, c:d]


def _hs(bgr):
    if bgr is None: return None
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
    return cv2.normalize(h, h, 1, 0, cv2.NORM_L1).astype(np.float32)


def _hsv3(bgr):
    if bgr is None: return None
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1, 2], None, [9, 4, 6], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(h, h, 1, 0, cv2.NORM_L1).astype(np.float32)


def _corr(a, b):
    return None if a is None or b is None else float(cv2.compareHist(a, b, cv2.HISTCMP_CORREL))


def _texture(bgr):
    """(HOG風, LBP) 上半身の模様"""
    if bgr is None: return None
    g = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy); ang = (np.arctan2(gy, gx) % np.pi) / np.pi * 9
    bi = np.minimum(ang.astype(int), 8)
    hog = np.zeros((4, 4, 9), np.float32)
    for r in range(4):
        for c in range(4):
            sl = (slice(r*16, r*16+16), slice(c*16, c*16+16))
            hog[r, c] = np.bincount(bi[sl].ravel(), mag[sl].ravel(), 9)
    hog = hog.ravel()
    hog = hog / (np.linalg.norm(hog) + 5.0 * 16)   # 弱い勾配(無地)は小さいまま残す（ノイズ増幅を防ぐ）
    p = np.pad(g, 1, mode="edge"); ctr = p[1:-1, 1:-1]; lbp = np.zeros(g.shape, np.uint8)
    for k, (dy, dx) in enumerate([(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]):
        lbp |= ((p[1+dy:65+dy, 1+dx:65+dx] >= ctr + 4).astype(np.uint8) << k)   # +4: 無地のノイズを無視
    lh = np.bincount(lbp.ravel(), minlength=256).astype(np.float32); lh /= lh.sum()
    return hog, lh


def _tex_sim(a, b):
    if a is None or b is None: return None
    hs = float(np.dot(a[0], b[0]) / (np.linalg.norm(a[0]) * np.linalg.norm(b[0]) + 1e-9))
    ls = float(np.minimum(a[1], b[1]).sum())
    return 0.5 * (hs + ls)


def _body(kp, thr=0.4):
    """背の高さに対する (肩幅, 腰幅, 脚の長さ, 胴の長さ) の比。足りなければ None"""
    if kp is None: return None
    k = np.asarray(kp, float)
    ok = lambda *ix: all(k[i, 2] >= thr for i in ix)
    if not ok(17, 15, 16, 5, 6, 11, 12, 18): return None
    P = lambda i: k[i, :2]
    H = (np.linalg.norm(P(17) - P(15)) + np.linalg.norm(P(17) - P(16))) / 2
    if H < 20: return None
    sh = np.linalg.norm(P(5) - P(6)); hp = np.linalg.norm(P(11) - P(12))
    leg = (np.linalg.norm(P(11) - P(15)) + np.linalg.norm(P(12) - P(16))) / 2
    tor = np.linalg.norm(P(18) - (P(11) + P(12)) / 2)
    return np.array([sh, hp, leg, tor]) / H


def _head(img, box, kp):
    if kp is not None:
        k = np.asarray(kp, float)
        if k[17, 2] >= 0.4 and k[18, 2] >= 0.4:
            y0, y1 = k[17, 1], k[18, 1]
            xc = (k[17, 0] + k[18, 0]) / 2; hw = max(8.0, (y1 - y0) * 0.9)
            h, w = img.shape[:2]
            a, b, c, d = int(max(0, y0)), int(min(h, y1)), int(max(0, xc - hw)), int(min(w, xc + hw))
            if b - a >= 3 and d - c >= 3: return _hsv3(img[a:b, c:d])
    return _hsv3(_crop(img, box, 0.0, 0.15, 0.2, 0.8))


def _feat(img, box, kp):
    box = [float(v) for v in box]
    up = _crop(img, box, 0.15, 0.55, 0.2, 0.8); lo = _crop(img, box, 0.55, 0.95, 0.2, 0.8)
    return {"up": _hs(up), "lo": _hs(lo), "tex": _texture(up), "head": _head(img, box, kp), "body": _body(kp)}


class Materials:
    def __init__(self, samples, use_reid=False, body_scale=0.12):
        self.S = [_feat(f, b, k) for f, b, k in samples]
        self.scale = body_scale
        self.reid = None
        if use_reid:
            from reid import ReID
            self.reid = ReID()
            self.RF = [self.reid.feature(f, b) for f, b, k in samples]

    def score(self, frame, box, kp=None):
        q = _feat(frame, box, kp)
        col, tex, head, body = [], [], [], []
        for s in self.S:
            u, l = _corr(q["up"], s["up"]), _corr(q["lo"], s["lo"])
            if u is not None and l is not None: col.append(min(u, l))
            t = _tex_sim(q["tex"], s["tex"]); t is not None and tex.append(t)
            h = _corr(q["head"], s["head"]); h is not None and head.append(h)
            if q["body"] is not None and s["body"] is not None:
                body.append(float(np.exp(-np.linalg.norm(q["body"] - s["body"]) / self.scale)))
        mx = lambda L: max(L) if L else None
        out = {"色": mx(col), "模様": mx(tex), "頭": mx(head), "体": mx(body), "見分けAI": None}
        if self.reid is not None:
            f = self.reid.feature(frame, box)
            v = [self.reid.sim(f, g) for g in self.RF]; v = [x for x in v if x is not None]
            out["見分けAI"] = mx(v)
        return out
