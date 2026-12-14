"""SAMURAI（SAM2.1）のコマごとの「本人がいる自信」と「塗った所の形」を取り出す。2026-12-05。
track_samurai.py と pipeline/track_samurai.py の両方から使う（同じ考え方で記録するため）。

なぜ: 1:44 のmember_mで、本人が左の端から出ていく所で SAMURAI が左の端の小さな部分とmember_gの体の2か所を同時に塗り（枠が 650px に広がった）、
  次のコマからmember_gに乗り移った。2:35 のmember_aも左の別の人に乗り移った。乗り移りを見分けるための値を残す。

取れる値（sam2 のコードを読んで確かめた所）:
  ・物の値: object_score_logits。sam2_base._forward_sam_heads が出し、propagate_in_video の後は
    inference_state["output_dict"]["non_cond_frame_outputs"][コマ]["object_score_logits"] にある（最初のコマは cond_frame_outputs）。
    0 より上なら「いる」。設定（configs/samurai/sam2.1_hiera_b+.yaml）の min_obj_score_logits=-1 なので、-1〜0 の間でも塗る。
  ・IoU予測: best_iou_score。選んだ候補（3つのマスクのうち1つ）の、SAM 自身による IoU の予測（0〜1、iou_prediction_use_sigmoid）。
    同じ所の "best_iou_score"。最初のコマ（示したコマ）には無い。
  ・動きの値: kf_score。カルマンの予測の枠と、選んだ候補の枠の IoU。SAMURAI の安定（stable_frames が 15 以上）の間だけ出る（ほかは None）。
  ・予測とのIoU: こちらで計算する。前のコマのカルマンの状態（pred.kf_mean / kf_covariance。SAM2Base の持ち物）を
    kf.predict で1コマ進めた枠と、このコマで塗った所の枠の IoU。安定でないコマでも出る。予測枠: その枠（元の大きさ）。
  注意: pred.reset_state() はカルマンの状態（kf_mean・stable_frames）を戻さない。区間が変わっても前の区間の動きを持ち越す。
    reset_kf() で戻せる（道具の --reset-kf）。
"""
import cv2, numpy as np


def _iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0]); ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0: return 0.0
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih
    return float(iw * ih / u) if u > 0 else 0.0


def _f(x):
    """tensor / 数 / None を小数（丸め）に"""
    if x is None: return None
    try: x = x.float().flatten()[0].item()
    except AttributeError: x = float(np.asarray(x).flatten()[0])
    return round(float(x), 3)


class 自信を見る:
    def __init__(self, pred, scale, min_area=20, keep=5):
        """pred: build_sam2_video_predictor の戻り。scale: 縮めた割合。min_area: 縮めた画像で、これより小さい塗りは数えない（画素）"""
        self.pred, self.scale, self.min_area, self.keep = pred, scale, min_area, keep
        self.new_segment()

    def new_segment(self):
        """読む区間が変わるとき（前のコマの枠と、前のコマのカルマンの状態を忘れる）"""
        self.prev_ref, self.prev_kf = None, None

    def reset_kf(self):
        p = self.pred
        p.kf_mean, p.kf_covariance, p.stable_frames = None, None, 0

    def frame(self, st, fi, mask_logits):
        """propagate_in_video が返した1コマ（fi, masks[0]）から、元の大きさの枠と自信の値を返す"""
        p, s = self.pred, self.scale
        od = st["output_dict"]
        out = od["non_cond_frame_outputs"].get(fi) or od["cond_frame_outputs"].get(fi) or {}
        m = (mask_logits[0] > 0.0).cpu().numpy().astype(np.uint8)
        H_, W_ = m.shape
        r = {"物の値": _f(out.get("object_score_logits")), "IoU予測": _f(out.get("best_iou_score")),
             "動きの値": _f(out.get("kf_score")), "予測とのIoU": None, "予測枠": None}
        # 塗った所: つながった領域ごとの面積（元の大きさの画素）と枠
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        regs = []
        for k in range(1, n):
            x, y, w, h, ar = stats[k]
            if ar < self.min_area: continue
            regs.append((int(ar), [round(x / s, 1), round(y / s, 1), round((x + w - 1) / s, 1), round((y + h - 1) / s, 1)]))
        regs.sort(key=lambda v: -v[0])
        box = None
        ys, xs = np.nonzero(m)
        if len(xs): box = [round(float(v) / s, 1) for v in (xs.min(), ys.min(), xs.max(), ys.max())]
        r["塗った所の数"] = len(regs)
        r["塗った所"] = [[round(ar / s / s)] + b for ar, b in regs[:self.keep]]
        # 2つ以上なら、前のコマの枠（前の box_近い方）に近い方の領域だけで枠を作る。
        # 数えない小さなかけらだけが離れてある時も、box はかけらまで広がる（1:43.85 のmember_mで 134〜770）ので、数えた1つの領域の枠にする
        near = box
        if len(regs) == 1 and n - 1 > 1: near = regs[0][1]
        if len(regs) >= 2 and self.prev_ref is None: near = regs[0][1]
        if len(regs) >= 2 and self.prev_ref is not None:
            ref = self.prev_ref
            sc = [(_iou(b, ref), -np.hypot((b[0] + b[2] - ref[0] - ref[2]) / 2, (b[1] + b[3] - ref[1] - ref[3]) / 2)) for _, b in regs]
            near = regs[max(range(len(regs)), key=lambda i: sc[i])][1]
        r["box_近い方"] = near
        # カルマン: 前のコマの状態を1コマ進めた枠と、このコマの枠の IoU（画像は SAM2 の中で image_size 四方に伸ばされている）
        if self.prev_kf is not None:
            mu, _ = p.kf.predict(*self.prev_kf)
            x0, y0, x1, y1 = p.kf.xyah_to_xyxy(mu[:4]); S = float(p.image_size)
            pb = [round(float(x0) / S * W_ / s, 1), round(float(y0) / S * H_ / s, 1), round(float(x1) / S * W_ / s, 1), round(float(y1) / S * H_ / s, 1)]
            r["予測枠"] = pb
            if box is not None: r["予測とのIoU"] = round(_iou(pb, box), 3)
        self.prev_kf = (np.array(p.kf_mean), np.array(p.kf_covariance)) if p.kf_mean is not None else None
        if near is not None: self.prev_ref = near
        return box, r


KEYS = ["物の値", "IoU予測", "動きの値", "予測とのIoU", "予測枠", "塗った所の数", "塗った所"]


def empty():
    return {k: None for k in KEYS} | {"box_近い方": None}
