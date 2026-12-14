"""製品の段階5（全員を追う）から呼ぶ SAMURAI（隠れている区間だけ読む）。2026-12-05。
写した元: app/track_samurai.py の「--hidden-from」の形（使用者が決めた本番: 隠れている区間だけ、体の点で示す、
  隠れる3秒前までの確かなコマから読む、20秒ずつ区切る、縮める 0.5）。元の道具は 一人を追う_結果 と sample_song の動画に決め打ちなので、
  作品のフォルダ（人.npz と作品の動画）で動くように写した。採用されなかった形（--memory・--start-rule clear・--prompt box）は写していない。
元との違い:
  ・全員の体の枠と体の点は、全員の見分けAI.npz / 体の点.npz の代わりに 作品の 人.npz（box・kp。(k, j) の番号は同じコマの中だけで通じる）
  ・出力の場所は --out で渡す（track_all.py が projects/<曲>/追跡の途中/{名前}_SAMURAI_隠れ.json にする）
SAMURAI 専用の環境で動かす（PyTorch が要る）:
  ..\\.venv_samurai\\Scripts\\python pipeline/track_samurai.py --work sample_song --name member_j --hidden-from <SAMURAIなしの結果.json> --out <出力.json>
"""
import argparse, json, os, sys, time, shutil, tempfile
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); TOOLS = os.path.dirname(HERE); ROOT = os.path.dirname(TOOLS)
SAM = os.path.abspath(os.path.join(ROOT, "models", "samurai"))
sys.path.insert(0, os.path.join(SAM, "sam2")); sys.path.insert(0, TOOLS)
from common import open  # noqa: E402  Windows でも UTF-8 で読み書きする
from samurai_conf import 自信を見る, KEYS, empty  # noqa: E402  コマごとの自信と塗った所の形（元の道具と同じ部品。2026-12-05）


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--hidden-from", required=True, help="SAMURAI なしの追跡の結果（t, box, state, watch.sure）のパス")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lead", type=float, default=2.0, help="隠れている区間の何秒前（見えていた所）から読み始めるか（2026-12-06 A7: 3.0→2.0）")
    ap.add_argument("--start-rule", choices=["clear", "sure"], default="clear",
                    help="読み始めのコマ（2026-12-06 A7）: clear=ほかの人と重ならない確かなコマを優先、sure=--lead 秒前までで確かなコマ")
    ap.add_argument("--clear-crowd", type=float, default=0.1, help="clear: ほかの人の体の枠が自分の枠にこの割合未満しか重ならない")
    ap.add_argument("--clear-max-back", type=float, default=6.0, help="clear: 隠れ始めから最大何秒前まで遡って重なりの少ないコマを探すか")
    ap.add_argument("--join", type=float, default=1.0, help="隠れている区間どうしの間がこの秒数より短ければ1つにまとめる")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--chunk", type=float, default=20.0, help="この秒数ずつ区切って回す")
    ap.add_argument("--model", default=os.path.join(SAM, "sam2", "checkpoints", "sam2.1_hiera_base_plus.pt"))
    ap.add_argument("--drop-absent", action=argparse.BooleanOptionalAction, default=False,
                    help="SAM2 の「物がいる」値（object_score_logits）が負のコマを「いない」（box None）にする（既定は無効）")
    ap.add_argument("--reset-kf", action=argparse.BooleanOptionalAction, default=True,
                    help="読む区間が変わるたびに SAMURAI の動きの予測（カルマン）を戻す（2026-12-06 A7: 既定を有効に）")
    ap.add_argument("--start", type=float, default=None, help="確かめ用: この時刻に重なる読み区間だけを読む")
    ap.add_argument("--end", type=float, default=None, help="確かめ用: この時刻で読むのをやめる")
    a = ap.parse_args()
    WD = os.path.join(ROOT, "作品", a.work)
    ST_ = json.load(open(os.path.join(WD, "設定.json")))
    cap = cv2.VideoCapture(os.path.join(ROOT, ST_["動画"])); fps = cap.get(cv2.CAP_PROP_FPS)
    HJ = json.load(open(a.hidden_from)); HT = HJ["t"]; HS = HJ["state"]
    runs = []
    for i, st_ in enumerate(HS):
        if st_ != "隠れている": continue
        if runs and HT[i] - runs[-1][1] <= a.join: runs[-1][1] = HT[i]
        else: runs.append([HT[i], HT[i]])
    Z = np.load(os.path.join(WD, "人.npz")); RKT, RBOX, RKP, RN = Z["t"], Z["box"], Z["kp"], Z["n"]

    def who(t_, box_):
        """時刻 t_ のコマで、box_ にいちばん重なる人 (k, j, その人の体の枠)。いなければ None（元の who と同じ。候補は 人.npz）"""
        k = int(np.argmin(np.abs(RKT - t_)))
        if abs(RKT[k] - t_) > 0.05: return None
        best, bn = 0.0, None
        for n in range(int(RN[k])):
            c = RBOX[k, n]
            if np.isnan(c).any(): continue
            iw = min(box_[2], c[2]) - max(box_[0], c[0]); ih = min(box_[3], c[3]) - max(box_[1], c[1])
            if iw > 0 and ih > 0:
                v = iw * ih / ((box_[2] - box_[0]) * (box_[3] - box_[1]) + (c[2] - c[0]) * (c[3] - c[1]) - iw * ih)
                if v > best: best, bn = v, n
        return (k, bn, RBOX[k, bn]) if bn is not None and best >= 0.3 else None

    def points(t_, box_):
        """体の点で示す: (点の並び, 1=この人/0=この人ではない)。作れなければ None（元の points と同じ）"""
        w_ = who(t_, box_)
        if w_ is None: return None
        k, n, b0 = w_; kp = RKP[k, n]
        pos = [kp[j, :2] for j in (18, 5, 6, 11, 12, 19) if kp[j, 2] >= 0.4]
        if len(pos) < 3: return None
        neg = []
        for j in range(int(RN[k])):
            if j == n: continue
            c = RKP[k, j, 19]
            if c[2] >= 0.4 and b0[0] <= c[0] <= b0[2] and b0[1] <= c[1] <= b0[3]: neg.append(c[:2])
        P_ = np.array(pos + neg, np.float32); L_ = np.array([1] * len(pos) + [0] * len(neg), np.int32)
        return P_, L_

    def crowd(t_, box_):
        """時刻 t_ のコマで、box_ にほかの人の枠がどれだけ重なっているか（最大割合）"""
        w_ = who(t_, box_)
        if w_ is None: return 9.0
        k, n, b0 = w_; ar = max(1e-6, (b0[2] - b0[0]) * (b0[3] - b0[1])); m = 0.0
        for j in range(int(RN[k])):
            if j == n: continue
            c = RBOX[k, j]
            if np.isnan(c).any(): continue
            iw = min(b0[2], c[2]) - max(b0[0], c[0]); ih = min(b0[3], c[3]) - max(b0[1], c[1])
            if iw > 0 and ih > 0: m = max(m, iw * ih / ar)
        return m

    segs = []
    sure_ = HJ.get("watch", {}).get("sure") or [True] * len(HT)
    for r0, r1 in runs:
        s0 = max(HT[0], r0 - a.lead)
        # 読み始めは、区間の --lead 秒前までで「確か」だったコマ（見えている）
        cand = [i for i, t_ in enumerate(HT) if t_ <= s0 and HS[i] == "見えている" and sure_[i] and HJ["box"][i]]
        if not cand:
            cand = [i for i, t_ in enumerate(HT) if t_ <= r0 and HS[i] == "見えている" and sure_[i] and HJ["box"][i]]
        if not cand: print("  隠れ %.1f〜%.1f  読み始めの確かなコマが無いので飛ばす" % (r0, r1)); continue
        j = max(cand)
        if a.start_rule == "clear":
            lo_t = max(HT[0], r0 - a.clear_max_back)
            cl = [i for i in cand if HT[i] >= lo_t and crowd(HT[i], HJ["box"][i]) < a.clear_crowd]
            if not cl:
                # --lead より少し近い位置（r0〜s0）に重ならないコマがあればそれを使う
                cand2 = [i for i, t_ in enumerate(HT) if s0 < t_ <= r0 and HS[i] == "見えている" and sure_[i] and HJ["box"][i]]
                cl = [i for i in cand2 if crowd(HT[i], HJ["box"][i]) < a.clear_crowd]
            if cl: j = max(cl)
        segs.append((HT[j], r1 + 0.2, HJ["box"][j]))
        print("  隠れ %.1f〜%.1f  読み始め %.1f（%.1f秒前）" % (r0, r1, HT[j], r0 - HT[j]))
    if a.start is not None or a.end is not None:
        lo = a.start if a.start is not None else -1e9; hi = a.end if a.end is not None else 1e9
        segs = [(s_, min(e_, hi), b_) for s_, e_, b_ in segs if s_ < hi and e_ > lo]
    print("隠れている区間 %d、読む秒数 %.1f" % (len(segs), sum(e - s for s, e, _ in segs)), flush=True)
    ts, boxes, cuts = [], [], []; t0 = time.time(); mem = 0
    near, W = [], {k: [] for k in KEYS}
    if segs:
        import torch
        from sam2.build_sam import build_sam2_video_predictor
        pred = build_sam2_video_predictor("configs/samurai/sam2.1_hiera_b+.yaml", a.model, device="cuda:0")
        see = 自信を見る(pred, a.scale)
    for si, (seg_s, seg_e, seg_b) in enumerate(segs):
        b = list(seg_b); cs = seg_s; first = True
        see.new_segment()
        if a.reset_kf: see.reset_kf()
        while cs < seg_e - 1e-6:
            ce = min(seg_e, cs + a.chunk)
            f0, f1 = int(round(cs * fps)), int(round(ce * fps))
            tmp = tempfile.mkdtemp(prefix="samurai_"); tl = []
            cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
            for i, f in enumerate(range(f0, f1 + 1)):
                ok, fr = cap.read()
                if not ok: break
                cv2.imwrite(os.path.join(tmp, "%05d.jpg" % i), cv2.resize(fr, None, fx=a.scale, fy=a.scale), [cv2.IMWRITE_JPEG_QUALITY, 92])
                tl.append(round(f / fps, 3))
            bl = [None] * len(tl); wl = [empty() for _ in tl]
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                st = pred.init_state(tmp, offload_video_to_cpu=True, offload_state_to_cpu=True)
                pp = points(cs, b) if first else None
                if pp is not None: pred.add_new_points_or_box(st, points=pp[0] * a.scale, labels=pp[1], frame_idx=0, obj_id=0)
                else: pred.add_new_points_or_box(st, box=[v * a.scale for v in b], frame_idx=0, obj_id=0)
                first = False
                for fi, _, masks in pred.propagate_in_video(st):
                    bx, w_ = see.frame(st, fi, masks[0])
                    if a.drop_absent and w_["物の値"] is not None and w_["物の値"] < 0: bx = None; w_["box_近い方"] = None
                    bl[fi] = bx; wl[fi] = w_
                pred.reset_state(st)
            shutil.rmtree(tmp, ignore_errors=True)
            skip = 1 if ts and tl and abs(tl[0] - ts[-1]) < 1e-6 else 0
            ts += tl[skip:]; boxes += bl[skip:]; cuts.append(round(cs, 2))
            near += [w_["box_近い方"] for w_ in wl[skip:]]
            for k in KEYS: W[k] += [w_[k] for w_ in wl[skip:]]
            last = [x for x in bl if x is not None]
            if not last: break
            b = last[-1]; cs = ce
        print("区間 %d/%d 済み（%.0f秒経過）" % (si + 1, len(segs), time.time() - t0), flush=True)
    if segs: mem = round(torch.cuda.max_memory_allocated() / 2**20)
    dt = time.time() - t0
    # t・box・watch.sure は今まで通り。足したもの: box_近い方、watch の自信の値（samurai_conf.py）
    out = {"name": a.name, "tracker": "SAMURAI", "t": ts, "box": boxes, "box_近い方": near,
           "watch": {"sure": [b_ is not None for b_ in boxes]} | W,
           "params": vars(a), "区切り": cuts, "秒数": round(dt, 1), "GPUの記憶の最大MB": mem, "隠れている区間": runs}
    json.dump(out, open(a.out, "w"), ensure_ascii=False)
    print("コマ %d、%.1f秒、GPU の記憶の最大 %d MB、枠なし %d → %s" % (len(ts), dt, mem, sum(1 for x in boxes if x is None), a.out))


if __name__ == "__main__":
    main()
