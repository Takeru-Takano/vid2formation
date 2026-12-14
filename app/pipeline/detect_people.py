#!/usr/bin/env python3
"""製品の段階2「人を見つける」（2026-12-05）。新しい曲でも、作品の設定.json と動画だけで動く（曲名・画面の大きさ・fps を決め打ちしない）。

1. 毎秒約12コマ（fps から決める。23.976 なら1コマおき）で、動画の最初から最後まで:
   人検出 YOLOX-x（rtmlib、models/yolox_x/）→ 体の点 RTMPose-x（Halpe26）→ 体の枠（見た目の材料.body_box）
   → 見分けAI の特徴（人の見分け.ReID、768）→ 髪と靴の色（髪と靴の色.hair・shoes、216）。
   → projects/<曲>/人.npz
       t (F,)  frame (F,)  時刻・動画のコマ番号
       box (F,M,4)   体の枠（体の点が足りなければ検出の枠）。いない所は NaN
       det (F,M,5)   検出の枠と確からしさ
       kp (F,M,26,3) 体の点 [x, y, 確からしさ]
       feat (F,M,768 float16)  hair (F,M,216)  shoe (F,M,216)   無い所は NaN
       n (F,)  そのコマの人数。M は全コマの最大人数（上限 --max-people）
2. 前後のコマの検出の枠の重なり（IoU）で短いかたまりにつなぐ。2人が重なる・つなぎ先が2つありうる・見た目が急に変わる所では切る
   （取り違えを混ぜない方が大事）。→ かたまり.json
3. かたまりを見た目（特徴の平均＋髪の色）で仲間分けする（同じ時刻に映る2つは合わせない。人数はわからない前提）。
   仲間ごとに「最も分かりやすい画像」の候補（ほかの人と重ならない・大きい・見た目が仲間の平均に近い）を3つ。→ 仲間.json
4. 確認の画像: projects/<曲>/確認/仲間.png（仲間ごとに代表3枚）

   候補を増やしたもの（2026-12-06）: 既定では、しきい値 0.02（--low-thr）で1回だけ検出し、同じ計算から2つ書く。
       人.npz            確からしさ 0.3（--det-thr）以上だけ（上限 --max-people）。今までと同じ中身・同じ番号
       人_低め_0.02.npz  全部（上限 --low-max-people）。0.3 以上の候補が 人.npz と同じ番号で前に並ぶ（確からしさの高い順のため）。
                         重みの材料つき。track_all.py --cands auto が使う
     体の点・見分けAI・髪と靴の色は枠ごとに独立なので、全部の候補に1回だけ計算して切り分ける（結果は別々に回したときと同じ）。
     --no-low で今までの形（0.3 だけ・人.npz だけ）に戻す。--out-name が 人.npz 以外の試しでは低めは書かない。

  python pipeline/detect_people.py --work sample_song [--start 30 --end 50]   # --start/--end は試し用（段階を「済み」にしない）
  python pipeline/detect_people.py --work sample_song --no-low                # 人.npz だけ（0.3 で検出。少し速い）
  python pipeline/detect_people.py --work sample_song --reuse                 # 人.npz を作り直さず、かたまり・仲間だけやり直す
  python pipeline/detect_people.py --work sample_song --det-thr 0.05 --max-people 30 --out-name 人_低め_0.05.npz --no-group
        # 一部しか見えない人も候補に入れる試し（2026-12-05）。人.npz は上書きしない
  python pipeline/detect_people.py --work sample_song --det-thr 0.01 --ranges 4-12,30-50 --out-name 人_低め_試し.npz --no-group

人.npz には、重みの材料（weight_materials の説明を参照）も入る:
  vis parts part_names size ov cover dup kp_same ov_hi cover_hi kp_same_hi dup_kp head_hi feat_hi
  full_box full_from vis_h height_fit det_thr
  python pipeline/detect_people.py --work sample_song --out-name 人_低め_0.02.npz --materials-only   # 材料だけ作り直す
  box は見えている所の枠（今まで通り）、full_box は体全体の枠の見込み。
  python pipeline/detect_people.py --work sample_song --det-thr 0.02 --detector nms-loose --nms-iou 0.85 --out-name 人_NMSゆるめ.npz --no-group
        # A4b の試し（2026-12-05）: 人検出の中の NMS（IoU 0.65）を外し、こちらで基準をゆるめた NMS をかける。
        # models/yolox_x/.../end2end_NMSなし.onnx を初回に作る（pip の onnx が要る）。npz の nms_kept は元の NMS でも残る候補か
"""
import argparse, json, math, os, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from project import Work, ROOT  # noqa: E402
from common import open, gpu_ready, font  # noqa: E402
from progress_log import record  # noqa: E402

STAGE = "2 人を見つける"; JOB = "人を見つける"
YOLOX_MODEL = ROOT / "models" / "yolox_x" / "20230928" / "yolox_onnx" / "yolox_x_8xb8-300e_humanart-a39d44ed" / "end2end.onnx"
POSE_MODEL = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606.zip"
NAN = np.nan


def iou(b, c):
    iw = min(b[2], c[2]) - max(b[0], c[0]); ih = min(b[3], c[3]) - max(b[1], c[1])
    if iw <= 0 or ih <= 0: return 0.0
    it = iw * ih
    return it / ((b[2] - b[0]) * (b[3] - b[1]) + (c[2] - c[0]) * (c[3] - c[1]) - it)


def iou_matrix(A, B):
    A = np.asarray(A, float).reshape(-1, 4); B = np.asarray(B, float).reshape(-1, 4)
    x0 = np.maximum(A[:, None, 0], B[None, :, 0]); y0 = np.maximum(A[:, None, 1], B[None, :, 1])
    x1 = np.minimum(A[:, None, 2], B[None, :, 2]); y1 = np.minimum(A[:, None, 3], B[None, :, 3])
    it = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    aa = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1]); ab = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return it / np.maximum(aa[:, None] + ab[None, :] - it, 1e-9)


# ---------------------------------------------------------------- 1b. 重みの材料（2026-12-05 追加）
# 後ろの列で一部しか見えない人も候補に入れるため、しきい値を下げたときに増える候補を、あとで重みを付けて選べるようにする材料。
# 部位: Halpe26 の点の番号
PARTS = {"頭": [0, 1, 2, 3, 4, 17], "肩": [5, 6, 18], "腰": [11, 12, 19], "膝": [13, 14], "足": [15, 16, 20, 21, 22, 23, 24, 25]}
PART_NAMES = list(PARTS)
KP_OK = 0.3


def _part_y(k, ok, name):
    """部位の高さ（見えている点の y の平均。頭はてっぺん＝いちばん上、足はいちばん下）"""
    idx = [j for j in PARTS[name] if ok[j]]
    if not idx: return None
    ys = k[idx, 1]
    return float(ys.min() if name == "頭" else ys.max() if name == "足" else ys.mean())


PAD_TOP, PAD_BOT = 0.04, 0.042  # 体の枠の、体の点の上下の余白（背の割合。全身の人の中央値）


def check_parts(yy, r_, lo=0.6, hi=1.6):
    """見えている部位 {部位: y} から、体の並びに合わない部位を外す（2026-12-06 弱い候補の高さ）。
    1) 上から順に y が増えていない部位を外す（2:35 のmember_kは、足先の点が膝より上に出て「全身」と見なされていた）。
    2) いちばん上の部位から測った背（長さ / 割合の差）が、ほかの部位から測った背の中央値の lo〜hi 倍に入らない一番下の部位を外す
       （0:06.5 のmember_jは、頭と肩しか見えていないのに、かかとの点が肩のすぐ下に出ていた）"""
    out = {}
    for p in PART_NAMES:
        if p in yy and (not out or yy[p] > max(out.values())): out[p] = yy[p]
    while len(out) >= 3:
        ps = list(out); u = ps[0]
        Hs = {q: (out[q] - out[u]) / (r_[q] - r_[u]) for q in ps[1:] if r_[q] - r_[u] >= 0.15}
        last = ps[-1]
        if last not in Hs or len(Hs) < 2: break
        ref = float(np.median([v for q, v in Hs.items() if q != last]))
        if lo * ref <= Hs[last] <= hi * ref: break
        del out[last]
    return out


def weight_materials(det, box, kp, n, top, bot, feat=None, parts_check=True):
    """1人ごとの重みの材料。det (F,M,5)・box (F,M,4)・kp (F,M,26,3)・n (F,) から作る（どのしきい値の組でも同じ式で作り直せる）。
    返すもの（F,M の配列。いない所は NaN か 0）:
      vis      体の点の見えている割合（確からしさ 0.3 以上の点の数 / 26）
      parts    (F,M,5) 頭・肩・腰・膝・足が見えているか（その部位の点が1つ以上 0.3 以上。頭だけは2つ以上）
      size     体の枠の高さ / 映像の高さ（黒い帯を除く）
      ov       ほかの人の検出の枠との IoU のいちばん大きいもの
      cover    自分の検出の枠のうち、ほかの1人の検出の枠に入っている割合のいちばん大きいもの
      dup      同じ人を2回数えている疑い（ov >= 0.7）
      kp_same  ほかの1人と体の点が重なっている割合のいちばん大きいもの（両方で見えている点のうち、枠の高さの 5% 以内にある割合）
      ov_hi・cover_hi・kp_same_hi  上の3つを「自分より確からしさの高い候補」だけと比べたもの。
               二重に数えた候補は、確かな方の候補と点が重なる（確かな方には付かない）。一部しか見えない本物は、前の人と点が重ならない
      dup_kp   体の点で見た二重の疑い（kp_same_hi >= 0.5）
      head_hi  頭の位置と、より確かな候補の頭の位置の近さ（いちばん近いもの。距離 / 体全体の見込みの高さ）。小さいほど二重の疑い
      feat_hi  見分けAI の特徴の似ている度合い（より確かな候補のうち、自分の枠がいちばん入っているものと。feat を渡したときだけ）
      full_box (F,M,4) 体全体の枠の見込み。頭と足の両方が見えていれば体の枠のまま。
               そうでなければ、見えている一番上の部位の高さから、近くの（頭も足も見えている）人の背の高さの関係で伸ばす
      full_from どの部位から見込んだか（0=全身が見えている、1=頭 2=肩 3=腰 4=膝 5=足、-1=見込めない）
      vis_h    見えている体の枠の高さ / 体全体の見込みの高さ
      full_how full_box の決め方（0=全身、1=自分の部位の長さ、2=部位の高さの直線、-1=見込めない）
    parts_check=True（2026-12-06）: 部位の並びと長さの釣り合いに合わない点を外してから見込む（check_parts）。全身の人の枠の下の端は、
      検出の枠が足の点より背の 10% 以上下に出ていれば、足の点＋余白にする。False で前の形
    """
    F, M = det.shape[:2]; band = float(bot - top + 1)
    vis = np.full((F, M), np.nan, np.float32); parts = np.zeros((F, M, 5), bool)
    size = np.full((F, M), np.nan, np.float32); ov = np.full((F, M), np.nan, np.float32)
    cover = np.full((F, M), np.nan, np.float32); kps = np.full((F, M), np.nan, np.float32)
    ovh = np.full((F, M), np.nan, np.float32); covh = np.full((F, M), np.nan, np.float32); kpsh = np.full((F, M), np.nan, np.float32)
    full = np.full((F, M, 4), np.nan, np.float32); ffrom = np.full((F, M), -1, np.int8); fhow = np.full((F, M), -1, np.int8); vish = np.full((F, M), np.nan, np.float32)
    # 1) 部位・見えている割合・重なり
    ys = {}  # (k,j) → {部位: y}
    samples = {p: [] for p in PART_NAMES}  # 頭も足も見えている人: 部位の y → (y, 背の高さ, 頭のてっぺんからの割合)
    for k in range(F):
        m = int(n[k])
        if not m: continue
        D = det[k, :m, :4]
        I = iou_matrix(D, D); np.fill_diagonal(I, 0)
        x0 = np.maximum(D[:, None, 0], D[None, :, 0]); y0 = np.maximum(D[:, None, 1], D[None, :, 1])
        x1 = np.minimum(D[:, None, 2], D[None, :, 2]); y1 = np.minimum(D[:, None, 3], D[None, :, 3])
        it = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
        ar = np.maximum((D[:, 2] - D[:, 0]) * (D[:, 3] - D[:, 1]), 1e-9)
        C = it / ar[:, None]; np.fill_diagonal(C, 0)
        ov[k, :m] = I.max(1) if m > 1 else 0; cover[k, :m] = C.max(1) if m > 1 else 0
        sc = det[k, :m, 4]; hi = sc[None, :] > sc[:, None]   # hi[j,i]: i の方が確か
        ovh[k, :m] = np.where(hi, I, 0).max(1); covh[k, :m] = np.where(hi, C, 0).max(1)
        K = kp[k, :m]; OK = K[:, :, 2] >= KP_OK
        for j in range(m):
            okj = OK[j]; vis[k, j] = okj.sum() / 26.0
            for pi, p in enumerate(PART_NAMES):
                c = sum(1 for q in PARTS[p] if okj[q]); parts[k, j, pi] = c >= (2 if p == "頭" else 1)
            bh = box[k, j, 3] - box[k, j, 1]; size[k, j] = bh / band
            # 体の点が重なる割合（二重に数えた人は、ほぼ同じ所に点が出る）
            best = 0.0; best_hi = 0.0
            for i in range(m):
                if i == j: continue
                both = okj & OK[i]
                if both.sum() < 4: continue
                d = np.linalg.norm(K[j, both, :2] - K[i, both, :2], axis=1)
                v = float((d < 0.05 * max(bh, 1.0)).mean()); best = max(best, v)
                if hi[j, i]: best_hi = max(best_hi, v)
            kps[k, j] = best; kpsh[k, j] = best_hi
            yy = {p: _part_y(K[j], okj, p) for pi, p in enumerate(PART_NAMES) if parts[k, j, pi]}
            ys[(k, j)] = yy
            if "頭" in yy and "足" in yy and vis[k, j] >= 0.75 and det[k, j, 4] >= 0.5 and ov[k, j] < 0.3:
                H = yy["足"] - yy["頭"]
                if H > 0.05 * band:
                    for p, y in yy.items(): samples[p].append((y, H, (y - yy["頭"]) / H))
    # 2) 部位の高さ → 背の高さ の直線（遠い人ほど上に写って小さい）。外れを2回除く
    fit = {}
    for p, S in samples.items():
        if len(S) < 8: continue
        A = np.array(S); keep = np.ones(len(A), bool)
        for _ in range(3):
            b, a0 = np.polyfit(A[keep, 0], A[keep, 1], 1)
            r = A[:, 1] - (b * A[:, 0] + a0); s = 1.4826 * np.median(np.abs(r[keep])) + 1e-6
            keep = np.abs(r) < 2.5 * s
        fit[p] = (b, a0, float(np.median(A[keep, 2])))
    # 3) 体全体の枠の見込み
    R_DEF = {"頭": 0.0, "肩": 0.186, "腰": 0.49, "膝": 0.707, "足": 1.0}  # 頭のてっぺん〜足の割合（sample_song の全身の人 2717 の中央値）
    for (k, j), yy in ys.items():
        bx = box[k, j]
        if parts_check:
            r_ = {p: (fit[p][2] if p in fit else R_DEF[p]) for p in PART_NAMES}
            yy = check_parts(yy, r_)
            if not yy: continue
            if "頭" in yy and "足" in yy:  # 全身: 枠は体の点の上下に余白（全身の人の中央値 4%）。検出の枠が前の人の脚まで出ていることがある（2:35 のmember_a）
                H = yy["足"] - yy["頭"]; b3 = min(float(bx[3]), yy["足"] + PAD_BOT * H) if bx[3] > yy["足"] + 0.1 * H else bx[3]
                full[k, j] = [bx[0], bx[1], bx[2], b3]; ffrom[k, j] = 0; vish[k, j] = 1.0; fhow[k, j] = 0; continue
            vis_p = [p for p in PART_NAMES if p in yy]
            u, l = vis_p[0], vis_p[-1]; dr_ = r_[l] - r_[u]
            if len(vis_p) >= 2 and dr_ >= 0.15:  # 自分の部位の長さ（上の端〜下の端）を割合で割る
                H = (yy[l] - yy[u]) / dr_; t0 = yy[u] - r_[u] * H
                okk = kp[k, j, :, 2] >= KP_OK; cx = float(np.mean(kp[k, j, okk, 0]))
                half = 0.15 * H
                full[k, j] = [min(bx[0], cx - half), min(bx[1], t0 - PAD_TOP * H), max(bx[2], cx + half), t0 + (1 + PAD_BOT) * H]
                ffrom[k, j] = PART_NAMES.index(u) + 1; vish[k, j] = (min(bx[3], full[k, j, 3]) - bx[1]) / H; fhow[k, j] = 1
                continue
        if "頭" in yy and "足" in yy:
            full[k, j] = bx; ffrom[k, j] = 0; vish[k, j] = 1.0; continue
        # 見えている部位が2つ以上で離れていれば、その人自身の長さ（例 頭〜肩）を体の割合で割って背を見込む
        # （頭の高さだけの直線は、しゃがむと頭が下がる分と遠近が打ち消し合って当てにならなかった。sample_song で傾き -0.02）
        vis_p = [p for p in PART_NAMES if p in yy and p in fit]
        H_own = None
        if len(vis_p) >= 2:
            u, l = vis_p[0], vis_p[-1]; dr_ = fit[l][2] - fit[u][2]
            if dr_ >= 0.15 and yy[l] > yy[u]: H_own = (yy[l] - yy[u]) / dr_
        for code, p in enumerate(PART_NAMES, 1):   # 見えている一番上の部位から
            if p in yy and p in fit:
                b, a0, r = fit[p]; H = b * yy[p] + a0
                if H_own is not None and (H <= 0 or 0.4 * H <= H_own <= 2.0 * H): H = H_own
                if H <= 0: continue
                t0 = yy[p] - r * H
                cx = float(np.nanmean(kp[k, j, kp[k, j, :, 2] >= KP_OK, 0])) if (kp[k, j, :, 2] >= KP_OK).any() else (bx[0] + bx[2]) / 2
                half = 0.15 * H
                full[k, j] = [min(bx[0], cx - half), min(bx[1], t0), max(bx[2], cx + half), max(bx[3], t0 + H)]
                ffrom[k, j] = code; vish[k, j] = (bx[3] - bx[1]) / H; fhow[k, j] = 2
                break
    # 4) 頭の位置・見た目を、より確かな候補と比べる
    headd = np.full((F, M), np.nan, np.float32); fsim = np.full((F, M), np.nan, np.float32)
    HI = PARTS["頭"]
    for k in range(F):
        m = int(n[k])
        if m < 2: continue
        K = kp[k, :m]; ok = K[:, HI, 2] >= KP_OK
        hp = np.array([K[j, HI][ok[j], :2].mean(0) if ok[j].any() else [np.nan, np.nan] for j in range(m)])
        sc = det[k, :m, 4]; D = det[k, :m, :4]
        for j in range(m):
            hi = np.where(sc > sc[j])[0]
            if not len(hi): continue
            Hh = full[k, j, 3] - full[k, j, 1] if not np.isnan(full[k, j]).any() else box[k, j, 3] - box[k, j, 1]
            if not np.isnan(hp[j]).any():
                d = np.linalg.norm(hp[hi] - hp[j], axis=1)
                if np.isfinite(d).any(): headd[k, j] = np.nanmin(d) / max(float(Hh), 1.0)
            if feat is not None:
                x0 = np.maximum(D[j, 0], D[hi, 0]); y0 = np.maximum(D[j, 1], D[hi, 1])
                x1 = np.minimum(D[j, 2], D[hi, 2]); y1 = np.minimum(D[j, 3], D[hi, 3])
                c = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
                i = hi[int(np.argmax(c))]
                if c.max() > 0:
                    a_, b_ = feat[k, j].astype(np.float32), feat[k, i].astype(np.float32)
                    if not (np.isnan(a_).any() or np.isnan(b_).any()):
                        fsim[k, j] = float(a_ @ b_ / (np.linalg.norm(a_) * np.linalg.norm(b_) + 1e-9))
    return {"head_hi": headd, "feat_hi": fsim, "vis": vis, "parts": parts, "size": size, "ov": ov, "cover": cover, "dup": ov >= 0.7, "kp_same": kps,
            "ov_hi": ovh, "cover_hi": covh, "kp_same_hi": kpsh, "dup_kp": kpsh >= 0.5,
            "full_box": full, "full_from": ffrom, "full_how": fhow, "vis_h": vish, "part_names": np.array(PART_NAMES),
            "height_fit": np.array([[*fit[p]] if p in fit else [np.nan] * 3 for p in PART_NAMES], np.float32)}


def parse_ranges(s):
    """'4-12,30-50,1:42-1:46' → [(4,12),(30,50),(102,106)]（秒）"""
    def sec(x):
        x = x.strip()
        if ":" in x: mm, ss = x.split(":"); return int(mm) * 60 + float(ss)
        return float(x)
    out = []
    for part in s.split(","):
        a_, b_ = part.split("-"); out.append((sec(a_), sec(b_)))
    return out


# ---------------------------------------------------------------- 1. 検出・体の点・特徴・色
class Detector:
    """YOLOX-x（end2end.onnx は NMS 込み）。rtmlib の YOLOX は確からしさを返さないので、推論の出力から自分で取る"""
    def __init__(self, device):
        from rtmlib import YOLOX
        self.m = YOLOX(str(YOLOX_MODEL), model_input_size=(640, 640), backend="onnxruntime", device=device)

    loose = False

    def __call__(self, img, thr):
        x, ratio = self.m.preprocess(img)
        out = self.m.inference(x)[0]
        b = out[0, :, :4] / ratio; s = out[0, :, 4]
        k = s >= thr
        return b[k], s[k]


# 2026-12-05 A4b: end2end.onnx の中の NMS（IoU 0.65。前の人とほぼ同じ枠の後ろの人が消える）を外した版
YOLOX_RAW = YOLOX_MODEL.with_name("end2end_NMSなし.onnx")
E2E_NMS_IOU = 0.65   # end2end.onnx の NonMaxSuppression の iou_threshold（node 1934）


def make_raw_model():
    """end2end.onnx から NMS の前の出力を取り出した版を作る（元のファイルは残す）。
    1930: (1,8400,4) 枠 x0,y0,x1,y1（640x640 の入力の座標。rtmlib の preprocess の ratio で割ると元の画像の座標）
    1932: (1,8400,80) 点数（物らしさ×種類。end2end と同じく種類 0=人 を使う）"""
    if YOLOX_RAW.exists(): return YOLOX_RAW
    import onnx.utils
    onnx.utils.extract_model(str(YOLOX_MODEL), str(YOLOX_RAW), ["input"], ["1930", "1932"])
    return YOLOX_RAW


def nms(B, S, iou_thr):
    """点数の高い順に、すでに残した枠との IoU が iou_thr を超えるものを消す（end2end の NMS と同じ考え方）。残した番号を返す"""
    order = np.argsort(-S); keep = []
    for i in order:
        if keep and iou_matrix(B[i:i + 1], B[keep]).max() > iou_thr: continue
        keep.append(int(i))
    return np.array(keep, int)


class DetectorLoose(Detector):
    """NMS を外した YOLOX-x の出力に、こちらで重なりの基準をゆるめた NMS をかける。
    返す3つ目: 元の end2end.onnx（IoU 0.65）でも残る候補か（nms_kept）。今の候補と増えた候補を1回の実行で見分けるため"""
    loose = True

    def __init__(self, device, iou_thr):
        from rtmlib import YOLOX
        self.m = YOLOX(str(make_raw_model()), model_input_size=(640, 640), backend="onnxruntime", device=device)
        self.iou_thr = iou_thr

    def __call__(self, img, thr):
        x, ratio = self.m.preprocess(img)
        bx, sc = self.m.inference(x)
        b = bx[0] / ratio; s = sc[0, :, 0]
        k = np.where(s >= min(thr, 0.01))[0]   # end2end の NMS は 0.01 以上を対象にしている
        b, s = b[k], s[k]
        kl = nms(b, s, self.iou_thr); k0 = set(nms(b, s, E2E_NMS_IOU).tolist())
        kl = kl[s[kl] >= thr]
        return b[kl], s[kl], np.array([i in k0 for i in kl], bool)


def low_thr(a):
    """候補を増やしたもの（人_低め_*.npz）も書くなら、そのしきい値。書かないなら None"""
    if a.no_low or a.out_name != "人.npz": return None
    if not (0 < a.low_thr < a.det_thr): return None
    return a.low_thr


def low_name(lo):
    return f"人_低め_{lo:g}.npz"


def detect_all(w, a):
    import cv2
    from body_features import body_box
    from reid import ReID
    from hair_shoe_color import hair, shoes
    S = w.settings
    W, H, fps, nfr = int(S["幅"]), int(S["高さ"]), float(S["fps"]), int(S["コマ数"])
    top, bot = int(S.get("映像の上の行", 0)), int(S.get("映像の下の行", H - 1))
    step = max(1, int(round(fps / a.rate)))
    if a.ranges:   # 試し: いくつかの範囲だけ
        frames = sorted({f for s0, s1 in parse_ranges(a.ranges)
                         for f in range(int(math.ceil(s0 * fps / step)) * step, min(nfr - 1, int(math.floor(s1 * fps))) + 1, step)})
        f0, f1 = frames[0], frames[-1]
        sel = "+".join(rf"between(n\,{s}\,{e})" for s, e in
                       [(int(math.ceil(s0 * fps / step)) * step, min(nfr - 1, int(math.floor(s1 * fps)))) for s0, s1 in parse_ranges(a.ranges)])
        vf = rf"select=({sel})*not(mod(n\,{step}))"
    else:
        f0 = int(math.ceil(a.start * fps / step)) * step
        f1 = min(nfr - 1, int(math.floor(a.end * fps))) if a.end is not None else nfr - 1
        frames = list(range(f0, f1 + 1, step))
        vf = rf"select=between(n\,{f0}\,{f1})*not(mod(n-{f0}\,{step}))"
    F = len(frames)
    w.progress(JOB, 0.5, f"AI を読み込んでいる（{F}コマを見る予定。{fps / step:.1f}コマ/秒）")

    gpu_ready()
    import onnxruntime as ort
    device = "cuda" if "CUDAExecutionProvider" in ort.get_available_providers() else "cpu"
    det = DetectorLoose(device, a.nms_iou) if a.detector == "nms-loose" else Detector(device)
    from rtmlib import RTMPose
    pose = RTMPose(POSE_MODEL, model_input_size=(288, 384), backend="onnxruntime", device=device)
    reid = ReID()
    gpu_ok = ("CUDAExecutionProvider" in det.m.session.get_providers() and "CUDAExecutionProvider" in pose.session.get_providers()
              and reid.device == "GPU")
    dev = "GPU" if gpu_ok else "CPU"
    if not gpu_ok:
        print("注意: GPU が使えず CPU で動きます（とても遅い）", file=sys.stderr)
        record(w, STAGE, "GPU が使えない", 分類="おかしな所", 画像=False, once=True,
               値={"検出": det.m.session.get_providers()[0], "体の点": pose.session.get_providers()[0], "見分け": reid.device},
               メモ="CPU で動かした。かかる時間が数倍になる")

    lo = low_thr(a)   # None なら今までの形（--det-thr だけ）
    thr_run = lo if lo is not None else a.det_thr
    Mx = max(a.max_people, a.low_max_people) if lo is not None else a.max_people
    t = np.array([f / fps for f in frames]); n = np.zeros(F, np.int16)
    box = np.full((F, Mx, 4), NAN, np.float32); dbox = np.full((F, Mx, 5), NAN, np.float32)
    kp = np.full((F, Mx, 26, 3), NAN, np.float32); feat = np.full((F, Mx, 768), NAN, np.float16)
    hh = np.full((F, Mx, 216), NAN, np.float32); sh = np.full((F, Mx, 216), NAN, np.float32)
    kept = np.zeros((F, Mx), bool)   # 元の end2end の NMS（IoU 0.65）でも残る候補か（--detector e2e なら全部 True）
    over = []  # 上限を超えたコマ（--det-thr 以上の数が --max-people を超えた）
    over_lo = []  # 低めの候補の数が --low-max-people を超えたコマ
    min_h = a.min_height * (bot - top + 1)

    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(w.video()), "-vf", vf, "-fps_mode", "passthrough",
                          "-frames:v", str(F), "-pix_fmt", "bgr24", "-f", "rawvideo", "-"],
                         stdout=subprocess.PIPE, bufsize=W * H * 3 * 4)
    t0 = time.time(); last = 0.0; k = 0
    with w.timer(STAGE, 装置=dev, 範囲=[round(float(t[0]), 2) if F else None, round(float(t[-1]), 2) if F else None],
                 段="検出・体の点・特徴", 出力=a.out_name, しきい値=a.det_thr, 検出=a.detector,
                 低め=None if lo is None else {"しきい値": lo, "出力": low_name(lo)}) as tm:
        while k < F:
            buf = p.stdout.read(W * H * 3)
            if len(buf) < W * H * 3: break
            img = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
            # 黒い帯を除いて検出（YOLOX は 640 に縮めるので、帯を除くと人が少し大きく写る）
            r_ = det(img[top:bot + 1], thr_run)
            B, Sc = r_[0], r_[1]; Kp = r_[2] if det.loose else np.ones(len(B), bool)
            if len(B):
                B = B.copy(); B[:, [1, 3]] += top
                B[:, [0, 2]] = B[:, [0, 2]].clip(0, W - 1); B[:, [1, 3]] = B[:, [1, 3]].clip(top, bot)
                ok = (B[:, 3] - B[:, 1] >= min_h) & (B[:, 2] - B[:, 0] >= 4)
                B, Sc, Kp = B[ok], Sc[ok], Kp[ok]
            order = np.argsort(-Sc)   # 確からしさの高い順（--det-thr 以上が前に来る＝人.npz と同じ番号）
            nh = int((Sc >= a.det_thr).sum())
            if nh > a.max_people: over.append((float(t[k]), nh))
            if lo is not None and len(order) > a.low_max_people: over_lo.append((float(t[k]), int(len(order))))
            order = order[:Mx]
            B, Sc, Kp = B[order], Sc[order], Kp[order]
            m = len(B); n[k] = m; kept[k, :m] = Kp
            if m:
                K, KS = pose(img, bboxes=[list(map(float, b)) for b in B])
                bodies = []
                for j in range(m):
                    kk = np.concatenate([K[j], KS[j][:, None]], 1)
                    kp[k, j] = kk; dbox[k, j, :4] = B[j]; dbox[k, j, 4] = Sc[j]
                    bb = body_box(kk.tolist())
                    if bb is None: bb = list(map(float, B[j]))
                    else:  # 体の点の枠は画面の中に収める
                        bb = [max(0.0, bb[0]), max(float(top), bb[1]), min(W - 1.0, bb[2]), min(float(bot), bb[3])]
                    box[k, j] = bb; bodies.append(bb)
                    hv = hair(img, kk); sv = shoes(img, kk)
                    if hv is not None: hh[k, j] = hv
                    if sv is not None: sh[k, j] = sv
                for j, f in enumerate(reid.features(img, bodies)):
                    if f is not None: feat[k, j] = f.astype(np.float16)
            k += 1
            pct = 1 + 88 * k / max(F, 1)
            if pct - last >= 1 or k == F:
                el = time.time() - t0; last = pct
                w.progress(JOB, pct, f"人を探している {k}/{F}コマ（{t[k - 1]:.0f}秒の所）残り約{el / k * (F - k) / 60:.1f}分")
        p.stdout.close(); p.wait()
        tm["コマ数"] = k; tm["1コマの秒数"] = round((time.time() - t0) / max(k, 1), 3)
    if k < F:  # 動画が予定より短かった
        print(f"注意: 読めたコマ {k}/{F}", file=sys.stderr)
        record(w, STAGE, "動画のコマが足りない", 分類="おかしな所", 画像=False, 値={"読めた": k, "予定": F})
        t, n, box, dbox, kp, feat, hh, sh, kept = t[:k], n[:k], box[:k], dbox[:k], kp[:k], feat[:k], hh[:k], sh[:k], kept[:k]
        frames = frames[:k]
    def write(name, cnt, thr):
        """各コマの前から cnt 人だけ残して書く（確からしさの高い順に並んでいるので、しきい値で切ると前の部分になる）。
        重みの材料はその組の中で作る"""
        cnt = np.minimum(cnt, n).astype(np.int16)
        M = max(1, int(cnt.max()) if len(cnt) else 1)
        live = np.arange(M)[None, :] < cnt[:, None]

        def cut(A, fill):
            B = A[:, :M].copy(); B[~live] = fill; return B
        bx, db, kq, fe, h_, s_, kpt = (cut(box, NAN), cut(dbox, NAN), cut(kp, NAN), cut(feat, NAN), cut(hh, NAN), cut(sh, NAN),
                                       cut(kept, False))
        wm = weight_materials(db, bx, kq, cnt, top, bot, fe)
        np.savez_compressed(w.path(name), t=t, frame=np.array(frames, np.int32), n=cnt, box=bx, det=db,
                            kp=kq, feat=fe, hair=h_, shoe=s_, fps=fps, step=step,
                            det_thr=thr, detector=a.detector, nms_iou=a.nms_iou if a.detector == "nms-loose" else E2E_NMS_IOU,
                            nms_kept=kpt, **wm)

    if lo is not None:
        write(low_name(lo), np.minimum(n, a.low_max_people), lo)
    n_hi = np.minimum((np.nan_to_num(dbox[..., 4], nan=-1.0) >= a.det_thr).sum(1), a.max_people)
    write(a.out_name, n_hi, a.det_thr)
    n = n_hi.astype(np.int16)   # 以下の記録は 人.npz の人数で見る
    if a.out_name != "人.npz":   # 試しの出力では、改善の記録を増やさない
        return dev, None
    if over_lo:
        record(w, STAGE, "低めの候補の数が上限を超えた", 分類="対応できない所", 時刻=over_lo[0][0], 画像=False,
               値={"上限": a.low_max_people, "コマ数": len(over_lo), "最大": max(c for _, c in over_lo), "しきい値": lo},
               メモ=f"{low_name(lo)} には確からしさの高い順に上限まで残した")
    # おかしな所: 上限を超えた・人数が急に増減した
    if over:
        record(w, STAGE, "人数が上限を超えた", 分類="対応できない所", 時刻=over[0][0], 画像=False,
               値={"上限": a.max_people, "コマ数": len(over), "最大": max(c for _, c in over)}, メモ="確からしさの高い順に上限まで残した")
    jumps = []
    for i in range(1, len(n)):
        if abs(int(n[i]) - int(n[i - 1])) >= a.jump: jumps.append(i)
    for i in jumps[:a.max_records]:
        record(w, STAGE, "人数が急に増減", 分類="おかしな所", 時刻=float(t[i]), 画像=False,
               値={"前": int(n[i - 1]), "後": int(n[i])}, once=True)
    return dev, len(jumps)


# ---------------------------------------------------------------- 2. かたまり
def link(Z, a):
    """前後のコマの検出の枠の IoU でつなぐ。迷う所は切る"""
    D, Fe, n = Z["det"], Z["feat"].astype(np.float32), Z["n"]
    F = len(n); tracks = []; live = {}   # live: 検出の番号 j → かたまりの番号（直前のコマ）
    cuts = {"重なり": 0, "つなぎ先が2つ": 0, "見た目が変わった": 0}

    def fe(k, j):
        f = Fe[k, j]
        return None if np.isnan(f).any() else f / (np.linalg.norm(f) + 1e-9)

    for k in range(F):
        m = int(n[k]); cur = D[k, :m, :4]
        # このコマの中で大きく重なる2人は、どちらもつながない（取り違えやすい）
        crowded = set()
        if m > 1:
            Ic = iou_matrix(cur, cur); np.fill_diagonal(Ic, 0)
            crowded = set(np.where(Ic.max(1) >= a.crowd)[0].tolist())
        new_live = {}
        if k > 0 and live and m:
            pj = sorted(live); prev = D[k - 1, pj, :4]
            I = iou_matrix(prev, cur)
            used_p, used_c = set(), set()
            for flat in np.argsort(-I, axis=None):
                r, c = divmod(int(flat), I.shape[1])
                if I[r, c] < a.link: break
                if r in used_p or c in used_c: continue
                used_p.add(r); used_c.add(c)
                if c in crowded: cuts["重なり"] += 1; continue
                row = np.sort(I[r])[::-1]; col = np.sort(I[:, c])[::-1]
                if (len(row) > 1 and row[1] >= a.link and row[1] >= a.ambig * row[0]) or \
                   (len(col) > 1 and col[1] >= a.link and col[1] >= a.ambig * col[0]):
                    cuts["つなぎ先が2つ"] += 1; continue
                tid = live[pj[r]]; tr = tracks[tid]
                f = fe(k, c)
                if f is not None and tr["fm"] is not None and float(f @ (tr["fm"] / (np.linalg.norm(tr["fm"]) + 1e-9))) < a.split:
                    cuts["見た目が変わった"] += 1; continue
                tr["k"].append(k); tr["j"].append(int(c))
                if f is not None: tr["fm"] = f if tr["fm"] is None else 0.7 * tr["fm"] + 0.3 * f
                new_live[int(c)] = tid
        for c in range(m):
            if c not in new_live:
                f = fe(k, c)
                tracks.append({"k": [k], "j": [c], "fm": f}); new_live[c] = len(tracks) - 1
        live = new_live
    for i, tr in enumerate(tracks): tr["番号"] = i
    drift_thr = float(getattr(a, "split_drift", 0.0))
    drift_win = int(getattr(a, "drift_win", 18))
    tracks, n_drift = split_drift_tracks(Z, tracks, thr=drift_thr, win=drift_win)
    cuts["途中で見た目が変わった"] = n_drift
    return tracks, cuts


def split_drift_tracks(Z, tracks, thr=0.65, win=18):
    """link() の後処理: 移動平均の追従（EMA drift）ですり抜けたトラック内部の緩やかな乗り移りを検出し分割する。
    前窓 win コマと後窓 win コマの平均特徴のコサイン類似度が thr 未満となる最小点で再帰的に分割する。
    各片は必ず win コマ以上になるため、過度に短い破片は作らない。thr <= 0 で無効化。"""
    if thr <= 0 or win <= 0:
        return tracks, 0
    Fe = Z["feat"].astype(np.float32)
    out = []
    n_cuts = 0

    def split_one(ks, js):
        nonlocal n_cuts
        L = len(ks)
        if L < 2 * win:
            out.append({"k": ks, "j": js})
            return
        fs = Fe[ks, js]
        valid = ~np.isnan(fs).any(axis=1)
        norms = np.linalg.norm(np.nan_to_num(fs), axis=1, keepdims=True) + 1e-9
        fn = np.where(valid[:, None], np.nan_to_num(fs) / norms, 0.0)
        cs = np.vstack([np.zeros((1, fn.shape[1]), np.float32), np.cumsum(fn, axis=0)])
        vc = np.concatenate([[0], np.cumsum(valid.astype(np.int32))])
        idx = np.arange(win, L - win + 1)
        pre_c = vc[idx] - vc[idx - win]
        post_c = vc[idx + win] - vc[idx]
        ok = (pre_c >= win // 2) & (post_c >= win // 2)
        if not ok.any():
            out.append({"k": ks, "j": js})
            return
        pre = cs[idx] - cs[idx - win]
        post = cs[idx + win] - cs[idx]
        pre_n = np.linalg.norm(pre, axis=1) + 1e-9
        post_n = np.linalg.norm(post, axis=1) + 1e-9
        sims = np.sum(pre * post, axis=1) / (pre_n * post_n)
        sims = np.where(ok, sims, 1.0)
        mi = int(np.argmin(sims))
        if float(sims[mi]) < thr:
            cut_at = int(idx[mi])
            n_cuts += 1
            split_one(ks[:cut_at], js[:cut_at])
            split_one(ks[cut_at:], js[cut_at:])
        else:
            out.append({"k": ks, "j": js})

    for tr in tracks:
        split_one(list(tr["k"]), list(tr["j"]))
    for i, tr in enumerate(out):
        tr["番号"] = i
    return out, n_cuts


# ---------------------------------------------------------------- 3. 仲間分け
def cluster(Z, tracks, a):
    """かたまりの平均の特徴＋髪の色の似ている度合いで、似ているものから合わせる（重心どうし）。同じコマにいる2つは合わせない"""
    import cv2
    Fe, Hr, t = Z["feat"].astype(np.float32), Z["hair"], Z["t"]
    F = len(t)
    use = [tr for tr in tracks if len(tr["k"]) >= a.min_track]
    if not use: return [], use
    fm, hm, wt = [], [], []
    for tr in use:
        f = np.array([Fe[k, j] for k, j in zip(tr["k"], tr["j"]) if not np.isnan(Fe[k, j]).any()])
        h = np.array([Hr[k, j] for k, j in zip(tr["k"], tr["j"]) if not np.isnan(Hr[k, j]).any()])
        if len(f): f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-9); f = f.mean(0)
        else: f = np.zeros(768, np.float32)
        fm.append(f); hm.append(h.mean(0) if len(h) else None); wt.append(len(tr["k"]))
    G = len(use)
    gf = np.array(fm) * np.array(wt)[:, None]          # 重み付きの合計（重心は正規化して使う）
    gh = [None if h is None else h * c for h, c in zip(hm, wt)]; gw = np.array(wt, float)
    ghw = np.array([0.0 if h is None else c for h, c in zip(hm, wt)])
    occ = np.zeros((G, F), bool)
    for i, tr in enumerate(use): occ[i, tr["k"]] = True
    alive = np.ones(G, bool); members = [[i] for i in range(G)]

    def cen(i):
        v = gf[i]; return v / (np.linalg.norm(v) + 1e-9)

    def hair_sim(i, J):
        out = np.zeros(len(J))
        if gh[i] is None: return out
        hi = (gh[i] / ghw[i]).astype(np.float32)
        for x, j in enumerate(J):
            if gh[j] is None: continue
            out[x] = (1.0 - cv2.compareHist(hi, (gh[j] / ghw[j]).astype(np.float32), cv2.HISTCMP_BHATTACHARYYA)) - a.hair_base
        return out

    def row(i):
        J = np.arange(G)
        C = np.array([cen(j) for j in J]) @ cen(i)
        s = C + a.hair_w * hair_sim(i, J)
        bad = (occ[i][None, :] & occ).any(1) | ~alive; bad[i] = True
        s[bad] = -np.inf
        return s

    S = np.full((G, G), -np.inf)
    for i in range(G): S[i] = row(i)
    S = np.minimum(S, S.T)  # 対称に
    while True:
        flat = int(np.argmax(S)); x, y = divmod(flat, G)
        if not np.isfinite(S[x, y]) or S[x, y] < a.join: break
        if x > y: x, y = y, x
        members[x] += members[y]; members[y] = []; alive[y] = False
        gf[x] += gf[y]; gw[x] += gw[y]; occ[x] |= occ[y]
        if gh[y] is not None:
            gh[x] = gh[y].copy() if gh[x] is None else gh[x] + gh[y]; ghw[x] += ghw[y]
        S[y, :] = -np.inf; S[:, y] = -np.inf
        r = row(x); S[x, :] = r; S[:, x] = r
    groups = [{"かたまり": [use[i]["番号"] for i in members[g]], "_m": members[g], "_c": cen(g)} for g in range(G) if alive[g]]
    return groups, use


def best_views(Z, use, g, a):
    """ほかの人と重ならない・大きい・見た目が仲間の平均に近いコマを3つ（なるべく時刻を離す）"""
    D, B, Fe, t, n = Z["det"], Z["box"], Z["feat"].astype(np.float32), Z["t"], Z["n"]
    cand = []
    for mi in g["_m"]:
        tr = use[mi]
        for k, j in zip(tr["k"], tr["j"]):
            f = Fe[k, j]
            if np.isnan(f).any(): continue
            others = [i for i in range(int(n[k])) if i != j]
            ov = max([iou(D[k, j, :4], D[k, i, :4]) for i in others], default=0.0)
            h = B[k, j, 3] - B[k, j, 1]
            sim = float(f / (np.linalg.norm(f) + 1e-9) @ g["_c"])
            # 重ならないコマを優先（重なるコマは、重ならないコマが足りないときだけ。重なりの分を減点）
            cand.append((ov > 0.02, float(sim + 0.5 * h / 1000.0 - 2.0 * ov), float(t[k]), k, j, float(ov)))
    cand.sort(key=lambda c: (c[0], -c[1])); out = []
    for gap in (a.view_gap, a.view_gap / 4, 0.0):   # 時刻を離せないときは間を縮める
        for over, sc, tt, k, j, ov in cand:
            if len(out) == 3: break
            if all(abs(tt - o["時刻"]) >= max(gap, 1e-6) for o in out):
                out.append({"時刻": round(tt, 3), "枠": [round(float(v), 1) for v in B[k, j]], "点": round(sc, 3),
                            "ほかの人との重なり": round(ov, 2)})
        if len(out) == 3: break
    return out


def contact_sheet(w, info, path, limit):
    import cv2
    from PIL import Image, ImageDraw
    show = [g for g in info if g["代表"]][:limit]
    if not show: return None
    TW, TH, L = 150, 290, 170
    img = Image.new("RGB", (L + TW * 3, TH * len(show)), (25, 25, 25)); dr = ImageDraw.Draw(img)
    f, fs = font(24), font(15)
    cap = cv2.VideoCapture(str(w.video()))
    for r, g in enumerate(show):
        dr.text((8, r * TH + 8), f"仲間 {g['番号']}", font=f, fill=(255, 255, 0))
        dr.text((8, r * TH + 44), f"{g['合計の長さ']:.1f}秒", font=fs, fill=(220, 220, 220))
        dr.text((8, r * TH + 66), f"{len(g['かたまり'])}かたまり", font=fs, fill=(220, 220, 220))
        for c, v in enumerate(g["代表"]):
            cap.set(cv2.CAP_PROP_POS_MSEC, v["時刻"] * 1000); ok, fr = cap.read()
            if not ok: continue
            x0, y0, x1, y1 = v["枠"]; bw, bh = x1 - x0, y1 - y0
            a_, b_ = int(max(0, x0 - 0.1 * bw)), int(max(0, y0 - 0.04 * bh))
            c_, d_ = int(min(fr.shape[1], x1 + 0.1 * bw)), int(min(fr.shape[0], y1 + 0.03 * bh))
            tile = Image.fromarray(cv2.cvtColor(fr[b_:d_, a_:c_], cv2.COLOR_BGR2RGB)); tile.thumbnail((TW - 6, TH - 26))
            img.paste(tile, (L + c * TW + 3, r * TH + 24))
            mm, ss = divmod(v["時刻"], 60)
            dr.text((L + c * TW + 3, r * TH + 3), f"{int(mm)}:{ss:04.1f}", font=fs, fill=(200, 200, 200))
    path.parent.mkdir(exist_ok=True); img.save(path)
    return path


def group_all(w, a):
    Z = dict(np.load(w.path(a.out_name)))
    suf = "" if a.out_name == "人.npz" else "_" + Path(a.out_name).stem.removeprefix("人").lstrip("_")  # 試しの出力は別名に
    t = Z["t"]; dt = float(Z["step"]) / float(Z["fps"])
    w.progress(JOB, 90, "かたまりにつないでいる")
    tracks, cuts = link(Z, a)
    TL = [{"番号": tr["番号"], "コマ": [[int(k), int(j)] for k, j in zip(tr["k"], tr["j"])],
           "始め": round(float(t[tr["k"][0]]), 3), "終わり": round(float(t[tr["k"][-1]]), 3)} for tr in tracks]
    w._write(f"かたまり{suf}.json", {"説明": "コマ は [人.npz のコマの番号, そのコマの中の人の番号]。始め・終わりは秒",
                               "切った所": cuts, "かたまり": TL})
    w.progress(JOB, 93, f"かたまり {len(tracks)}個を見た目で仲間分けしている")
    groups, use = cluster(Z, tracks, a)
    dur = lambda g: sum(len(use[i]["k"]) for i in g["_m"]) * dt
    groups.sort(key=lambda g: -dur(g))
    info = []
    for gi, g in enumerate(groups):
        info.append({"番号": gi + 1, "かたまり": sorted(g["かたまり"]), "合計の長さ": round(dur(g), 2),
                     "代表": best_views(Z, use, g, a) if dur(g) >= a.view_min else []})
    small = len(tracks) - len(use)
    w._write(f"仲間{suf}.json", {"説明": "仲間＝同じ人らしいかたまりの集まり（名前は段階3で付ける）。合計の長さは秒、代表は分かりやすい画像の候補（時刻と体の枠）",
                           "短くて仲間分けしなかったかたまり": small, "仲間": info})
    w.progress(JOB, 97, "確認の画像を作っている")
    png = contact_sheet(w, info, w.path("確認") / f"仲間{suf}.png", a.sheet_rows)
    return tracks, cuts, info, small, png


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--start", type=float, default=0.0); ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--reuse", action="store_true", help="人.npz（--out-name）を作り直さない")
    ap.add_argument("--out-name", default="人.npz", help="出力の npz の名前（試しは 人_低め_0.15.npz など別名に。かたまり・仲間も別名になる）")
    ap.add_argument("--materials-only", action="store_true", help="--out-name の npz の重みの材料だけ作り直して終わる")
    ap.add_argument("--no-group", action="store_true", help="かたまり・仲間を作らない（人.npz だけ）")
    ap.add_argument("--ranges", default=None, help="試し: いくつかの範囲だけ見る（秒。例 4-12,30-50,1:42-1:46）")
    ap.add_argument("--rate", type=float, default=12.0, help="1秒に何コマ見るか（目安）")
    ap.add_argument("--max-people", type=int, default=20)
    ap.add_argument("--det-thr", type=float, default=0.3, help="検出の確からしさの下限")
    ap.add_argument("--low-thr", type=float, default=0.02,
                    help="候補を増やしたもの（人_低め_<これ>.npz）のしきい値。このしきい値で1回だけ検出し、--det-thr 以上を切り出して 人.npz にする")
    ap.add_argument("--low-max-people", type=int, default=30, help="人_低め の1コマの候補の上限")
    ap.add_argument("--no-low", action="store_true", help="人_低め を書かない（今までの形: --det-thr で検出して 人.npz だけ）")
    ap.add_argument("--detector", choices=["e2e", "nms-loose"], default="e2e",
                    help="e2e=end2end.onnx（NMS 込み IoU 0.65）。nms-loose=NMS を外した版にこちらで --nms-iou の NMS をかける（A4b の試し）")
    ap.add_argument("--nms-iou", type=float, default=0.85, help="--detector nms-loose の NMS の重なりの基準")
    ap.add_argument("--min-height", type=float, default=0.06, help="映像の高さに対する枠の高さの下限")
    ap.add_argument("--jump", type=int, default=3, help="前のコマから人数がこれ以上増減したら記録する")
    ap.add_argument("--max-records", type=int, default=20)
    ap.add_argument("--link", type=float, default=0.3, help="前後のコマでつなぐ IoU の下限")
    ap.add_argument("--ambig", type=float, default=0.7, help="2番目の候補が1番目のこの割合以上なら迷う＝切る")
    ap.add_argument("--crowd", type=float, default=0.45, help="同じコマで2人の IoU がこれ以上なら切る")
    ap.add_argument("--split", type=float, default=0.5, help="見た目の似ている度合いがこれ未満で切る")
    ap.add_argument("--split-drift", type=float, default=0.65,
                    help="トラック途中で見た目が徐々に変わった箇所を切る前後窓の類似度の下限（0で無効）")
    ap.add_argument("--drift-win", type=int, default=18,
                    help="途中の見た目変化を比べる前後の窓のコマ数（分割後の各片の最短コマ数にもなる）")
    ap.add_argument("--min-track", type=int, default=3, help="仲間分けするかたまりの最短コマ数")
    ap.add_argument("--join", type=float, default=0.62, help="仲間を合わせる似ている度合いの下限")
    ap.add_argument("--hair-w", type=float, default=0.3, help="髪の色の重み")
    ap.add_argument("--hair-base", type=float, default=0.7, help="髪の色の似ている度合いの基準（これより上なら足し、下なら引く）")
    ap.add_argument("--view-min", type=float, default=1.0, help="代表画像を選ぶ仲間の最短の長さ（秒）")
    ap.add_argument("--view-gap", type=float, default=2.0, help="代表画像どうしの時刻の間（秒）")
    ap.add_argument("--sheet-rows", type=int, default=40, help="確認画像に載せる仲間の数")
    a = ap.parse_args()
    w = Work(a.work)
    if a.materials_only:
        if a.out_name == "人.npz": sys.exit("--materials-only は --out-name で別名の npz を指定する（人.npz はほかの道具が使っているので上書きしない）")
        S = w.settings; top, bot = int(S.get("映像の上の行", 0)), int(S.get("映像の下の行", int(S["高さ"]) - 1))
        Z = dict(np.load(w.path(a.out_name)))
        Z.update(weight_materials(Z["det"], Z["box"], Z["kp"], Z["n"], top, bot, Z["feat"]))
        np.savez_compressed(w.path(a.out_name), **Z); print("材料を作り直した:", w.path(a.out_name)); return
    full = a.start <= 0 and a.end is None and not a.ranges and a.out_name == "人.npz"
    T0 = time.time()
    try:
        w.progress(JOB, 0, "始める")
        dev = "前の計算"
        jumps = None
        if not (a.reuse and w.path(a.out_name).exists()):
            dev, jumps = detect_all(w, a)
        tracks, cuts, info, small, png = [], None, [], None, None
        if not a.no_group:
            with w.timer(STAGE, 装置="CPU", 段="かたまり・仲間分け", 出力=a.out_name) as tm:
                tracks, cuts, info, small, png = group_all(w, a)
                tm["かたまり"] = len(tracks); tm["仲間"] = len(info)
        Z = np.load(w.path(a.out_name)); n = Z["n"]
        summary = {"コマ数": int(len(n)), "人数の中央値": float(np.median(n)) if len(n) else 0, "人数の最大": int(n.max()) if len(n) else 0,
                   "かたまり": len(tracks), "仲間": len(info), "装置": dev, "秒数": round(time.time() - T0, 1)}
        lo = low_thr(a)
        if lo is not None and w.path(low_name(lo)).exists():
            summary["候補を増やしたもの"] = low_name(lo)
            summary["低めの候補の数の中央値"] = float(np.median(np.load(w.path(low_name(lo)))["n"])) if len(n) else 0
        if full: w.stage_done(STAGE, **summary)
        w.progress(JOB, 100, f"できた: 人数の中央値 {summary['人数の中央値']:.0f}・かたまり {len(tracks)}・仲間 {len(info)}", done=True)
        print(json.dumps({**summary, "人数が急に増減": jumps, "切った所": cuts, "短いかたまり": small, "確認の画像": str(png),
                          "仲間の長さ（秒）": [g["合計の長さ"] for g in info[:30]]}, ensure_ascii=False))
    except Exception as e:
        w.progress(JOB, 0, "失敗", error=f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
