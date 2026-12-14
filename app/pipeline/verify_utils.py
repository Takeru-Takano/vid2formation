"""段階3.5「同じ人かの確認」と 段階5.5「自信が持てない所の確認」が共通で使う部品（製品 スコープ1、2026-12-05）。

- 人.npz の読み込み、(k, j) の探し方（時刻と枠から）
- 13人の見本での「その人らしさ」と競り（まとめて決める.py と同じ考え方: 見分けAI の似ている度合いの最大 ＋ 髪の色 × 0.5）
- 確かめの写真（枠を描いた少し広めの切り抜き）
- 確定.json に足す（同じ元・同じ時刻・同じ名前の古い答えは置き換える）
試し（--tag _試し）のときは、出力の名前に _試し を付け、本物の 登録.json・見本.json・確定.json は書かない。
"""
import json, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from project import Work, ROOT, TOOLS, DEFAULT_NAMES  # noqa: E402
from common import open  # noqa: E402

HAIR_W = 0.5   # 髪の色の重み（まとめて決める.py の --hair。2026-12-05 使用者が 0.5 で採用）
SURE = 0.05    # 競りがこれ以上なら確か（まとめて決める.py の --sure）


def tagged(name, tag):
    """'同じ人かの確認の候補.json' + '_試し' → '同じ人かの確認の候補_試し.json'。
    答えは '…の答え.json' で終わらないとサーバーが保存できないので、'同じ人かの確認_試しの答え.json' にする"""
    if not tag: return name
    if name.endswith("の答え.json"): return name[:-len("の答え.json")] + tag + "の答え.json"
    p = Path(name); return p.stem + tag + p.suffix


def resolve(p):
    """相対パスは ルート → app → いまの場所 の順に探す（サーバーは pipeline/ で動かすため）"""
    p = Path(p)
    if p.is_absolute(): return p
    for base in (ROOT, TOOLS, Path.cwd()):
        if (base / p).exists(): return base / p
    return ROOT / p


def load_json(p, default=None):
    p = Path(p)
    return json.load(open(p)) if p.exists() else default


def _plain(o):
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    raise TypeError(type(o))


def write_json(p, obj):
    p = Path(p); tmp = p.with_suffix(p.suffix + ".tmp")
    json.dump(obj, open(tmp, "w"), ensure_ascii=False, indent=1, default=_plain); os.replace(tmp, p)


def emoji_of(w):
    if w.settings.get("絵文字") is False: return {n: "" for n, _ in (w.names() or [])}  # 2026-12-09: 絵文字なしの作品は出さない
    d = {n: e for n, e in (w.names() or [])}
    for n, e in DEFAULT_NAMES: d.setdefault(n, e)
    return d


def iou(b, c):
    iw = min(b[2], c[2]) - max(b[0], c[0]); ih = min(b[3], c[3]) - max(b[1], c[1])
    if iw <= 0 or ih <= 0: return 0.0
    it = iw * ih
    return it / ((b[2] - b[0]) * (b[3] - b[1]) + (c[2] - c[0]) * (c[3] - c[1]) - it)


class People:
    """人.npz（t, frame, n, box, det, feat, hair）と、見分けのための正規化した特徴"""
    def __init__(self, w):
        Z = np.load(w.path("人.npz"))
        self.t, self.frame, self.n = Z["t"], Z["frame"], Z["n"]
        self.box, self.det = Z["box"], Z["det"]
        self.kp = Z["kp"] if "kp" in Z.files else None   # Halpe26 [コマ,人,26,3]。写真に骨組みを描く
        fe = Z["feat"].astype(np.float32)
        self.has = ~np.isnan(fe).any(-1)
        fe = np.nan_to_num(fe); self.fe = fe / (np.linalg.norm(fe, axis=-1, keepdims=True) + 1e-9)
        hr = np.nan_to_num(Z["hair"].astype(np.float32)); hr = np.clip(hr, 0, None)
        s = hr.sum(-1, keepdims=True); self.hhas = s[..., 0] > 0
        self.hr = np.sqrt(hr / np.maximum(s, 1e-9))   # バタチャリヤ係数 = √p・√q

    def k_of(self, t):
        return int(np.argmin(np.abs(self.t - t)))

    def j_of(self, k, box, min_iou=0.3):
        """コマ k で box にいちばん重なる人の番号（重なりが min_iou 未満なら None）"""
        best, bj = min_iou, None
        for j in range(int(self.n[k])):
            b = self.box[k, j]
            if np.isnan(b).any(): continue
            v = iou(box, b)
            if v >= best: best, bj = v, j
        return bj

    def overlap(self, k, j):
        """コマ k の人 j が、ほかの人とどれだけ重なっているか（検出の枠の IoU の最大）"""
        D = self.det[k]; m = int(self.n[k])
        return max([iou(D[j, :4], D[i, :4]) for i in range(m) if i != j], default=0.0)


class Samples:
    """名前ごとの見本（(k, j) の並び）から、各候補の名前ごとの似ている度合い（見分けAI の最大 ＋ 髪 × HAIR_W）を出す"""
    def __init__(self, P, samples):
        self.P = P; self.names = list(samples)
        self.G = []; self.H = []
        for n in self.names:
            ks = [(k, j) for k, j in samples[n] if P.has[k, j]]
            self.G.append(np.array([P.fe[k, j] for k, j in ks]) if ks else np.zeros((1, P.fe.shape[-1]), np.float32))
            hs = [P.hr[k, j] for k, j in samples[n] if P.hhas[k, j]]
            self.H.append(np.array(hs) if hs else None)

    def scores(self, k, j):
        """(名前の数,) の似ている度合い。特徴が無ければ None"""
        P = self.P
        if not P.has[k, j]: return None
        s = np.array([float((g @ P.fe[k, j]).max()) for g in self.G])
        if P.hhas[k, j]:
            for i, h in enumerate(self.H):
                if h is None: continue
                bc = float((h @ P.hr[k, j]).max())
                s[i] += HAIR_W * (1 - np.sqrt(max(0.0, 1 - bc)))
        return s

    def margin(self, k, j, name):
        """競り = 自分の名前 − ほかの人でいちばん高い。と、そのいちばん高いほかの人"""
        s = self.scores(k, j)
        if s is None: return None, None
        i = self.names.index(name); o = s.copy(); o[i] = -9; a = int(o.argmax())
        return float(s[i] - o[a]), self.names[a]


def samples_kj(P, path):
    """見本.json（{"見本": {名前: [{t, box, k?, j?}]}}）を {名前: [(k, j)]} に。k, j が無ければ時刻と枠から探す"""
    S = load_json(path, {}).get("見本", {})
    out = {}
    for n, L in S.items():
        r = []
        for s in L:
            k = s.get("k"); j = s.get("j")
            if k is None or j is None:
                k = P.k_of(s["t"]); j = P.j_of(k, s["box"])
            if j is not None: r.append((int(k), int(j)))
        out[n] = r
    return out


# Halpe26 の骨組み（BGR）。左は橙、右は水色、胴は黄、頭は白
_L, _R, _T, _H = (0, 150, 255), (255, 200, 0), (0, 230, 255), (240, 240, 240)
BONES = [((0, 1), _H), ((0, 2), _H), ((1, 3), _H), ((2, 4), _H), ((0, 18), _H),
         ((5, 18), _T), ((6, 18), _T), ((18, 19), _T), ((11, 19), _T), ((12, 19), _T), ((5, 11), _T), ((6, 12), _T),
         ((5, 7), _L), ((7, 9), _L), ((11, 13), _L), ((13, 15), _L), ((15, 20), _L), ((15, 24), _L),
         ((6, 8), _R), ((8, 10), _R), ((12, 14), _R), ((14, 16), _R), ((16, 21), _R), ((16, 25), _R)]
OVERLAP_LABEL = 0.5   # 重なりがこれ以上なら 写真に「重なっています」の札


def overlap_share(box, others):
    """ほかの人の枠が対象の枠にどれだけ入っているか（いちばん多い人の、対象の枠の面積に対する割合）"""
    ar = max(1.0, (box[2] - box[0]) * (box[3] - box[1])); mx = 0.0
    for o in others:
        iw = min(box[2], o[2]) - max(box[0], o[0]); ih = min(box[3], o[3]) - max(box[1], o[1])
        if iw > 0 and ih > 0: mx = max(mx, iw * ih / ar)
    return float(mx)


def frame_others(P, k, j, box, touch=0.0):
    """コマ k で、対象（j、無ければ box にいちばん重なる人）以外の人の枠のうち、対象の枠にかかるもの"""
    if j is None: j = P.j_of(k, box, 0.3)
    out = []
    for i in range(int(P.n[k])):
        if i == j: continue
        o = P.box[k, i]
        if np.isnan(o).any() or iou(box, o) >= 0.9: continue   # ほぼ同じ枠は対象自身（j の探し損ね）
        if overlap_share(box, [o]) > touch: out.append(np.array(o, float))
    return out, j


def render_photo(fr, box, kp=None, others=(), dim=(), color=(0, 220, 0), margin=(0.8, 0.15, 0.1), long_side=640,
                 include_others=False, label=True, max_h=None):
    """写真を描いて切り抜いた画像を返す（2026-12-09）。
    - ほかの人の枠（others）は細い灰色の線。dim の枠の中は暗くする（対象の枠の中は暗くしない）
    - kp（対象の体の点 [26,3]）があれば色付きの骨組み（左 橙・右 水色・胴 黄）。確からしさ 0.3 未満の点・線は描かない
    - 対象の枠は太い緑のまま。重なりが OVERLAP_LABEL 以上なら 上に「重なっています」の札
    - margin = (左右, 上, 下) の広げ幅（枠の幅・高さ に対する割合）"""
    import cv2
    fr = fr.copy(); H, W = fr.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in box]; bw, bh = x1 - x0, y1 - y0
    cx0, cy0, cx1, cy1 = x0, y0, x1, y1
    if include_others:
        for o in others:
            cx0, cy0, cx1, cy1 = min(cx0, o[0]), min(cy0, o[1]), max(cx1, o[2]), max(cy1, o[3])
    bx = (max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1)))
    if len(dim):
        dark = fr.copy(); dark[:] = (fr * 0.35).astype(fr.dtype)
        m = np.zeros((H, W), np.uint8)
        for o in dim: cv2.rectangle(m, (int(o[0]), int(o[1])), (int(o[2]), int(o[3])), 255, -1)
        m[bx[1]:bx[3], bx[0]:bx[2]] = 0   # 対象の枠の中は暗くしない
        fr[m > 0] = dark[m > 0]
    for o in others: cv2.rectangle(fr, (int(o[0]), int(o[1])), (int(o[2]), int(o[3])), (170, 170, 170), 2)
    cv2.rectangle(fr, (int(x0), int(y0)), (int(x1), int(y1)), color, max(3, int(bh / 90)))
    if kp is not None:
        kp = np.asarray(kp, float); th = max(2, int(bh / 110)); r = max(3, int(bh / 70))
        for (a, b), c in BONES:
            if kp[a, 2] > 0.3 and kp[b, 2] > 0.3 and not np.isnan(kp[[a, b], :2]).any():
                cv2.line(fr, (int(kp[a, 0]), int(kp[a, 1])), (int(kp[b, 0]), int(kp[b, 1])), c, th, cv2.LINE_AA)
        for q in range(26):
            if kp[q, 2] > 0.3 and not np.isnan(kp[q, :2]).any() and q not in (17, 19):
                cv2.circle(fr, (int(kp[q, 0]), int(kp[q, 1])), r, (255, 255, 255), -1, cv2.LINE_AA)
    a, b = int(max(0, cx0 - margin[0] * bw)), int(max(0, cy0 - margin[1] * bh))
    c, d = int(min(W, cx1 + margin[0] * bw)), int(min(H, cy1 + margin[2] * bh))
    img = fr[b:d, a:c]
    h, ww = img.shape[:2]; s = (max_h / h) if max_h else (long_side / max(h, ww))
    if s < 1: img = cv2.resize(img, (max(1, round(ww * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    if label and overlap_share(box, others) >= OVERLAP_LABEL:
        from PIL import Image, ImageDraw
        from common import font
        im = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); dr = ImageDraw.Draw(im)
        f = font(max(14, min(26, img.shape[1] // 9))); t = "重なっています"
        l, t0, r_, b_ = dr.textbbox((6, 6), t, font=f)
        dr.rectangle((l - 4, t0 - 3, r_ + 4, b_ + 3), fill=(200, 40, 40)); dr.text((6, 6), t, font=f, fill=(255, 255, 255))
        img = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    return img


def save_photo(cap, P, k, box, path, color=(0, 220, 0), others=(), long_side=640, include_others=False, j=None, dim_given=True):
    """コマ k を読み、box を太い枠・体の点を色付きの骨組みで描き、ほかの人の枠の中を暗くして、まわりを広めに切り抜いて jpg に書く。
    others は呼び出し側が足す灰色の枠。同じコマのほかの人（P.box）で枠にかかるものは自動で足す。
    dim_given=False なら 呼び出し側の others は暗くしない（同じ人の別の枠など）"""
    import cv2
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(P.frame[k])); ok, fr = cap.read()
    if not ok: return False
    auto, j = frame_others(P, k, j, box)
    given = [np.asarray(o, float) for o in others if o is not None and not np.isnan(o).any()]
    given = [o for o in given if all(iou(o, q) < 0.7 for q in auto)]
    kp = P.kp[k, j] if (P.kp is not None and j is not None) else None
    img = render_photo(fr, box, kp, auto + given, dim=auto + (given if dim_given else []), color=color, long_side=long_side,
                       include_others=include_others)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if ok: Path(path).write_bytes(buf.tobytes())
    return ok


def add_confirmed(w, tag, 元, 確定=(), 隠れている=(), 違う=()):
    """確定.json（試しなら 確定_試し.json）に足す。同じ元・同じ時刻（0.01秒）・同じ名前の古いものは置き換える（答え直しに対応）"""
    p = w.path(tagged("確定.json", tag))
    D = load_json(p, {}) or {}
    for key, new in (("確定", 確定), ("隠れている", 隠れている), ("違う", 違う)):
        old = D.get(key, [])
        keys = {(e["元"], round(e["t"], 2), e["名前"]) for e in new}
        D[key] = [e for e in old if (e.get("元"), round(e.get("t", -1), 2), e.get("名前")) not in keys] + list(new)
        D[key].sort(key=lambda e: (e["t"], e["名前"]))
    D["説明"] = ("利用者が確かめた答え。確定: その時刻のその人（k, j は 人.npz のコマと番号）。違う: その時刻のその枠はその人ではない。"
               "隠れている: その時刻その人は隠れている。元: 3.5 同じ人かの確認 / 5.5 自信が持てない所の確認")
    write_json(p, D)
    return p


def timer(w, tag, stage, **info):
    """試し（tag あり）は かかった時間.json に書かない"""
    from contextlib import nullcontext
    return nullcontext({}) if tag else w.timer(stage, **info)


def fmt_t(t):
    m, s = divmod(float(t), 60); return f"{int(m)}:{s:04.1f}"
