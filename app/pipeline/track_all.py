"""製品の段階5「全員を追う」（2026-12-05）: 一人を追うの本番（使用者が採用した形。一人を追う_採用の記録.md の 16〜21）を、
作品のフォルダで、名前の数だけ回す。

写した元（本番の道具は変えずに、ここへ写して作品向けに直した）:
  ・道筋の決め方・画面の外・隠れている間の枠・SAMURAI の contain・確か … app/まとめて決める.py（ビタビ法。乗り換え −0.3、
    隠れている −0.03/コマ、追い始めから前後の両方向、画面の外の判定、競り ≥ 0.05 で同じ人が続けば確か）
  ・その人らしさ … まとめて決める.py（見本との見分けAI の似ている度合いの最大 ＋ 髪の色×0.5（1 − バタチャリヤ距離）、自分 − ほかの人で最大）
  ・SAMURAI … app/track_samurai.py --hidden-from の形を pipeline/track_samurai.py に写した（隠れている区間だけ、体の点で示す、3秒前から）
  ・隠れている人の扱いの3つの直し（2026-12-05 使用者が採用） … まとめて決める.py の --exit-out・--behind-one・--drop-empty（同じ既定値）
  ・SAMURAI の乗り移りの見分け・隠した人の後ろに付いていく（2026-12-05/06） … まとめて決める.py の --sam-check・--follow-hider（同じ既定値）
  ・ぶつかりの数え方 … app/全員の結果を確かめる.py（2人とも「見えている」で枠の重なり ≥ 0.5）
本番との違い:
  ・候補は 作品の 人.npz（全編、毎秒約12コマ、1コマの人数は可変 M。(k, j) の j はそのコマの中だけの番号）。本番は 0:30〜の13本の並びだった。
    そのため「同じ人が続く」（確かの条件）は、前のコマの候補と枠が 0.3 以上重なること（本番の乗り換えなしと同じ条件）にした。
  ・見本の特徴と髪の色は、動画から読み直さず 人.npz の (k, j) の feat・hair をそのまま使う。
  ・追い始めは、登録の仲間（登録.json → 仲間.json → かたまり.json）の中で「その人らしさ」がいちばん高いコマ。確定.json の「確定」があればその中から。
    登録.json が無ければ見本の (k, j) の中から。
  ・確定.json: 「確定」はその時刻その候補に決める（ほかの人はその候補を選べない）、「違う」はその人に選べない、「隠れている」はその時刻を隠れているに決める。
  ・ぶつかりの直し（S15 の調べ）: 全員を決めたあと、2人とも見えていて同じ候補 (k, j) を指す区間で、後から入ってきた方（直前に隠れている・画面の外）が、
    どちらも直前に見えていたときは点数の下がりが小さい方が、その区間だけその候補を選べなくして決め直す（--fix-rounds 回まで）。
    直らなかったコマは2人とも「確か」を外す。
  ・動画の最初で「最初に見えるまで」の隠れている区間は、最初に見えた枠が端にあり内へ向かっていれば画面の外（入る前）にする。
    だれも映っていないコマ（人.npz の人数 0）は「画面の外（映っていない）」にする（本番は 0:30 からなので無かった）。
出力: projects/<曲>/{名前}_追跡.json（本番の {名前}_まとめて決める.json と同じ形 ＋ j（選んだ候補の番号、隠れているは −1）・競り）、ぶつかり.json、
  途中のもの（SAMURAI なしの結果・SAMURAI の結果）は 追跡の途中/。
  python pipeline/track_all.py --work sample_song [--names a,b] [--samurai none|auto|reuse] [--samples 見本_試し.json] [--names-from <JSON>] [--out-dir 試し_追跡]
                           [--cands 人.npz|人_低め_0.02.npz] [--no-weak] [--weak-gain 0.2 --weak-cap 0.1 --weak-log 0.003 --weak-switch 0.15 ...]
増えた候補（2026-12-06 採用の記録 25）: 候補のファイルに重みの材料があれば、確からしさ 0.3 未満を「弱い候補」とし、
  二重（体の点が確かな候補と重なる）・人でない物（確からしさ < 0.1 で確かな枠に入らない）・動かない物は使わない。
  残りは、1回目（弱い候補なし）で「確か」に見えている人を除いた競りで、隠れている（−0.03/コマ）より少しだけ得になる点数にする。
  枠は体全体の見込み（full_box。自分の部位の長さで背を見込めない頭だけの枠は近くの人の背まで伸ばし、隠している前の人より奥にする）。弱い候補を選んだコマは「確か」にせず、watch の「弱い候補」に印を付ける。
一瞬見える所・隠した人の決め直し・足元を奥に（2026-12-06 まとめて決める.py から写した。採用の記録 29）: --glimpse・--hider-jump-x 0.5・--foot-behind・--no-sam-lower。
  製品の違い: 一瞬の候補は同じ候補のファイル（弱い候補も含む。競りはふつうの競り）、ほかの人の「見えている・確か」はこの回の全員の結果で見る、
  一瞬のコマは道筋（j）を −1 のまま watch の「一瞬」に印、--foot-margin 0.05（本番 0.1）、
  隠れ始めの隠した人は --hider-cover front（重なりがいちばん大きい人の足元が本人と同じ高さなら、本人の枠をより多く覆う手前の人。2:24 のmember_i）。
"""
import argparse, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from project import Work, ROOT, TOOLS  # noqa: E402
from common import open  # noqa: E402
STAGE, JOB = "5 全員を追う", "全員を追う"
SPY = os.path.join(str(ROOT), ".venv_samurai", "Scripts", "python.exe")
NEG = -1e9


# ---------------------------------------------------------------- 部品（まとめて決める.py から写したもの）
def iou(b, c):
    iw = min(b[2], c[2]) - max(b[0], c[0]); ih = min(b[3], c[3]) - max(b[1], c[1])
    if iw <= 0 or ih <= 0: return 0.0
    it = iw * ih
    return it / ((b[2] - b[0]) * (b[3] - b[1]) + (c[2] - c[0]) * (c[3] - c[1]) - it)


def iou_mat(A, B):
    """A (n,4) と B (m,4) の重なり（NaN は 0）"""
    A = np.asarray(A, np.float64); B = np.asarray(B, np.float64)
    iw = np.minimum(A[:, None, 2], B[None, :, 2]) - np.maximum(A[:, None, 0], B[None, :, 0])
    ih = np.minimum(A[:, None, 3], B[None, :, 3]) - np.maximum(A[:, None, 1], B[None, :, 1])
    it = iw * ih
    u = ((A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1]))[:, None] + ((B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]))[None] - it
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where((iw > 0) & (ih > 0), it / u, 0.0)
    return np.nan_to_num(r)


def similarity(FE, X, ok, GF, GH, hair_w):
    """その人らしさの元（まとめて決める.py の S13）: S[k, j, p] = 見本 p との見分けAI の似ている度合いの最大 ＋ hair_w × 髪の似ている度合い
    FE (K,M,768) は NaN を 0 にしたもの、X (K,M,216) は髪のヒストグラムの平方根（無い所は 0）、GH[p] は見本の髪の平方根"""
    S = np.stack([(FE @ g.T).max(-1) if len(g) else np.full(FE.shape[:2], -1.0, np.float32) for g in GF], -1).astype(np.float32)
    if hair_w:
        has = X.sum(-1) > 0
        SC = np.zeros(S.shape, np.float32)
        for p_, gs in enumerate(GH):
            if len(gs): SC[..., p_] = 1 - np.sqrt(np.clip(1 - (X @ np.array(gs).T).max(-1), 0, 1))  # 1 − バタチャリヤ距離
        SC[~has] = 0  # 取れない候補は、誰にも足さない（差がつかない）
        S = S + hair_w * SC
    return S


def margin(S, ok, p):
    """競り: 自分 − ほかの人でいちばん高い"""
    C = S[..., p] - np.delete(S, p, axis=-1).max(-1); C[~ok] = -9
    return C


def weak_marks(Z, ok, T, thr, dup, np_det, np_cover, st_sec, st_iou, st_frac):
    """増えた候補（確からしさ thr 未満の「弱い候補」）の見分け（2026-12-06 S20 の調べ・採用の記録 25）。
    Z は detect_people.py の weight_materials() の材料が入った npz。返すのは weak（使える弱い候補）と、使わない理由ごとの (K,P) の印。
      二重      : より確かな候補と体の点が重なる（kp_same_hi ≥ dup）。S20 で二重の 70% を当て、本物を誤ったのは 8個中1個
      人でない物: 確からしさ < np_det なのに、より確かな枠に入っていない（cover_hi < np_cover）。左の壁の同じ所 x≈447 など
      動かない  : より確かな枠に入っていない（cover_hi < np_cover）弱い候補が、前後 st_sec 秒のコマの st_frac 以上で同じ所（重なり ≥ st_iou）に出る"""
    det = np.nan_to_num(Z["det"][..., 4], nan=-1.0); K, P = det.shape
    weak = ok & (det < thr)
    khi = np.nan_to_num(Z["kp_same_hi"]); chi = np.nan_to_num(Z["cover_hi"])
    why = {"二重": weak & (khi >= dup)}
    why["人でない物"] = weak & ~why["二重"] & (det < np_det) & (chi < np_cover)
    st = np.zeros((K, P), bool)
    if st_sec > 0:
        BX = Z["box"].astype(np.float64)
        for k, j in zip(*np.where(weak & ~why["二重"] & ~why["人でない物"] & (chi < np_cover))):
            qs = np.where(np.abs(T - T[k]) <= st_sec)[0]; hit = 0
            for q in qs:
                m = np.where(weak[q])[0]
                if len(m) and iou_mat(BX[k, j][None], BX[q, m]).max() >= st_iou: hit += 1
            st[k, j] = hit >= st_frac * len(qs)
    why["動かない"] = st
    bad = why["二重"] | why["人でない物"] | why["動かない"]
    return weak & ~bad, why


def extend_short(BOX, weak, strong, ratio):
    """弱い候補の枠の高さが、同じコマの確かな候補（上の端が近いもの。無ければ全員）の高さの中央値の ratio 倍より低ければ、
    上の端はそのままで、下へその高さまで伸ばす。BOX を直し、伸ばした数を返す"""
    n_ = 0
    for k, j in zip(*np.where(weak)):
        S_ = BOX[k][strong[k]]
        if not len(S_): continue
        hs = S_[:, 3] - S_[:, 1]; b = BOX[k, j]
        near = np.abs(S_[:, 1] - b[1]) <= 0.15 * hs
        ref = float(np.median(hs[near] if near.any() else hs))
        if b[3] - b[1] < ratio * ref: BOX[k, j, 3] = b[1] + ref; n_ += 1
    return n_


def behind_front(BOX, weak, strong, cover_min=0.3, gap=0.02):
    """弱い候補（一部しか見えない人）の足元が、その枠を隠している確かな候補（弱い候補の枠に cover_min 以上入っている中でいちばん多いもの）の
    足元より手前（画面の下）にあれば、その人の足元より少し奥（その人の背の gap 倍だけ上）にする（2026-12-06。隠れている人の足元が
    前の人より手前にあるのはおかしい: 2:13.97 のmember_a・2:35 のmember_k）。BOX を直し、直した数を返す"""
    n_ = 0
    for k, j in zip(*np.where(weak)):
        S_ = BOX[k][strong[k]]; b = BOX[k, j]
        if not len(S_) or not np.isfinite(b).all(): continue
        x0 = np.maximum(S_[:, 0], b[0]); x1 = np.minimum(S_[:, 2], b[2]); y0 = np.maximum(S_[:, 1], b[1]); y1 = np.minimum(S_[:, 3], b[3])
        c = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None) / max((b[2] - b[0]) * (b[3] - b[1]), 1e-9)
        i = int(np.argmax(c))
        if c[i] < cover_min: continue
        lim = S_[i, 3] - gap * (S_[i, 3] - S_[i, 1])
        if b[3] > lim and lim > b[1] + 0.3 * (b[3] - b[1]): BOX[k, j, 3] = lim; n_ += 1
    return n_


def weak_score(S, p, ex, det, thr, hide_cost, gain, cap, logw):
    """弱い候補の点数（その人 p について）。隠れている（−hide_cost/コマ）より少しだけ得になる程度にする:
      −hide_cost ＋ gain × min(競り', cap) ＋ logw × log(確からしさ / thr)
    競り' は、1回目（弱い候補なし）でそのコマに別の候補で「確か」に見えている人（ex (K,N)）を除いて、自分 − ほかの人でいちばん高い。
    一部しか見えない人の頭だけの枠は、前の人に似て見えることが多い（0:04〜0:12 のmember_jは前のジーンズの人に負ける）ため。
    除く人で全員いなくなるときは cap"""
    Sx = np.where(ex[:, None, :], -np.inf, S); Sx = np.delete(Sx, p, axis=-1).max(-1)
    Cp = np.where(np.isfinite(Sx), S[..., p] - Sx, cap)
    return -hide_cost + gain * np.clip(Cp, -1, cap) + logw * np.log(np.clip(det, 1e-3, None) / thr)


def viterbi(C, BOX, ok, order, n0, switch, hide_cost, allow=None, wk=None, wsw=None):
    """まとめて決める.py の viterbi を行列で計算するようにしたもの（同じ結果）。
    order（コマの並び。最初が追い始め）に沿って、点数の合計がいちばん高い候補の並びを返す。状態 P = 隠れている。
    allow (K, P+1): False の候補はそのコマで選べない（確定.json・ぶつかりの直し）
    wk (K, P): 弱い候補。隠れている ↔ 弱い候補 の乗り換えは −wsw（弱い候補は出たり消えたりするので、隠れるとの行き来を軽くする）"""
    P = C.shape[1]; H = P
    score = np.full(P + 1, NEG); score[n0] = 0.0
    back = np.zeros((len(order), P + 1), int)
    for q in range(1, len(order)):
        k, kp_ = order[q], order[q - 1]
        TR = np.full((P + 1, P + 1), -switch / 2)  # 隠れる・現れる
        TR[:P, :P] = np.where(ok[kp_][:, None] & (iou_mat(BOX[kp_], BOX[k]) >= 0.3), 0.0, -switch)
        if wk is not None:
            TR[H, :P] = np.where(wk[k], -wsw, -switch / 2); TR[:P, H] = np.where(wk[kp_], -wsw, -switch / 2)
        TR[H, H] = 0.0
        V = score[:, None] + TR
        V[score <= NEG / 2, :] = -np.inf
        arg = V.argmax(0); best = V[arg, np.arange(P + 1)]
        best = np.where(np.isfinite(best), best, NEG); arg = np.where(np.isfinite(V.max(0)), arg, 0)
        em = np.append(C[k], -(hide_cost[k] if np.ndim(hide_cost) else hide_cost))  # hide_cost はコマごとの (K,) でもよい（--hide-near-free）
        new = best + em
        bad = np.append(~ok[k], False)
        if allow is not None: bad = bad | ~allow[k]
        new[bad] = NEG
        back[q] = arg; score = new
    pth = [int(np.argmax(score))]
    for q in range(len(order) - 1, 0, -1): pth.append(int(back[q, pth[-1]]))
    viterbi.last_score = float(score.max())  # 点数の合計（ぶつかりの直しで「点数の下がり」を比べるのに使う）
    return pth[::-1]


def decide(C, BOX, ok, k0, n0, switch, hide_cost, allow=None, wk=None, wsw=None):
    """追い始めから後ろへ、と、追い始めから前へ（まとめて決める.py と同じ）。返すのは (ks, path)"""
    K = C.shape[0]
    fwd = viterbi(C, BOX, ok, list(range(k0, K)), n0, switch, hide_cost, allow, wk, wsw); sc = viterbi.last_score
    bwd = viterbi(C, BOX, ok, list(range(k0, -1, -1)), n0, switch, hide_cost, allow, wk, wsw) if k0 > 0 else [n0]
    if k0 > 0: sc += viterbi.last_score
    decide.last_score = sc
    return list(range(0, K)), bwd[::-1][:-1] + fwd


def outside_of(boxes, T, VW, v_bot, entering=False, exit_out=True):
    """画面の外（まとめて決める.py と同じ）: 隠れている区間の直前に見えていた枠が、手前側の端（左・右・下）の近くにあり、
    直前の0.5秒で外へ向かっていたら、その区間は「画面の外」。T はそれぞれの時刻。
    exit_out=True（まとめて決める.py --exit-out。2026-12-05 使用者が採用）: 最後まで戻ってこない隠れている区間（1秒以上）は、
    端でなくても「画面の外（戻らない）」（3:00 の退場）
    entering=True（製品で足した）: 最初に見えるまでの区間は、最初に見えた枠が端の近くにあり、その後0.5秒で内へ向かっていれば画面の外"""
    outside = [None] * len(boxes); i = 0
    while i < len(boxes):
        if boxes[i] is not None: i += 1; continue
        e = i
        while e < len(boxes) and boxes[e] is None: e += 1
        j = i - 1
        if j >= 0:
            t_ = T[j]; j0 = j
            while j0 - 1 >= 0 and boxes[j0 - 1] is not None and T[j0 - 1] >= t_ - 0.5: j0 -= 1
            x0, y0, x1, y1 = boxes[j]; b0 = boxes[j0]; bw_, bh_ = max(x1 - x0, 1), max(y1 - y0, 1)
            dt_obs = max(float(T[j] - T[j0]), 1e-6)
            vx = ((x0 + x1) / 2 - (b0[0] + b0[2]) / 2) / dt_obs
            vy = (y1 - b0[3]) / dt_obs
            gap = max(float(T[min(e, len(T) - 1)] - T[j]), 0.0)
            left_d, right_d, front_d = max(x0, 0), max(VW - x1, 0), max(v_bot - y1, 0)
            # 推定速度が欠落区間中も続くと仮定して、身体枠が物理境界に届く時間を見積もる。
            # 端から遠いだけの枠や、外向き移動の根拠がない末尾欠落は退場と断定しない。
            reach = []
            if vx < -1: reach.append((left_d / -vx, "左", x0 <= 5 or (x0 < bw_ and vx < 0)))
            if vx > 1: reach.append((right_d / vx, "右", x1 >= VW - 5 or (x1 > VW - bw_ and vx > 0)))
            if vy > 1: reach.append((front_d / vy, "手前", y1 >= v_bot - 5 or (y1 > v_bot - 0.1 * bh_ and vy > 0)))
            plausible = [(sec, label) for sec, label, near in reach if near and sec <= gap + max(float(T[1] - T[0]) if len(T) > 1 else 0.1, 0.1)]
            # --no-exit-out は末尾の欠落だけを抑止する。途中区間の物理的な境界到達判定は従来どおり。
            edge = min(plausible)[1] if plausible and (e < len(boxes) or exit_out) else None
            if edge:
                for q in range(i, e): outside[q] = edge
        elif entering and e < len(boxes):
            t_ = T[e]; j1 = e
            while j1 + 1 < len(boxes) and boxes[j1 + 1] is not None and T[j1 + 1] <= t_ + 0.5: j1 += 1
            x0, y0, x1, y1 = boxes[e]; b1 = boxes[j1]; bw_, bh_ = x1 - x0, y1 - y0
            dx = (b1[0] + b1[2]) / 2 - (x0 + x1) / 2
            edge = None
            if x0 <= 5 or (x0 < bw_ and dx > 0): edge = "左"
            elif x1 >= VW - 5 or (x1 > VW - bw_ and dx < 0): edge = "右"
            elif y1 >= v_bot - 5 or (y1 > v_bot - 0.1 * bh_ and b1[3] < y1): edge = "手前"
            if edge:
                for q in range(i, e): outside[q] = edge
        i = e
    return outside


def fill_hidden(boxes, outside):
    """隠れている間は前後の見えた枠を直線でつなぐ（まとめて決める.py と同じ）"""
    vis = [i for i, b in enumerate(boxes) if b is not None]
    out = list(boxes)
    for i in range(len(boxes)):
        if boxes[i] is None and vis and outside[i] is None:
            j0 = max([v for v in vis if v < i], default=None); j1 = min([v for v in vis if v > i], default=None)
            if j0 is not None and j1 is not None:
                w = (i - j0) / (j1 - j0); out[i] = [(1 - w) * p + w * q for p, q in zip(boxes[j0], boxes[j1])]
            else:
                out[i] = boxes[j0 if j0 is not None else j1]
    return out


def cover(b, c):
    """b のうち c に重なっている割合（まとめて決める.py と同じ）"""
    iw = min(b[2], c[2]) - max(b[0], c[0]); ih = min(b[3], c[3]) - max(b[1], c[1])
    return 0.0 if iw <= 0 or ih <= 0 else iw * ih / max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))


def glimpse(pth, ks, T, BOX, ok, C, H, G, free=None, c_min=0.08, run=1.0, speed=0.5, short=0.7, use=None, feet=None):
    """まとめて決める.py --glimpse（2026-12-06 採用の記録 27）: 決めた後、run 秒以上の隠れている区間の中で、その人らしさ（競り）C ≥ c_min、
    前後に見えた所（または前に拾った所）から動ける範囲（枠の幅 ＋ 背×speed×経った秒数）の中、ほかの人の「見えている・確か」の枠と
    重ならない（free(b, k) が True）候補のうち、競りがいちばん高いものを「見えている（一瞬）」として拾う（確かにはしない）。
    頭や上半身だけの枠（高さが前に見えた本人の short 倍より低い）は、上の端と左右の真ん中はそのまま、大きさを本人の枠にする。
    製品では候補は1つのファイル（弱い候補も含む）なので、本番の「足す候補」は無い。use (K,P) で拾ってよい候補をしぼる。
    feet (K,P)（2026-12-08 朝 --glimpse-feet-keep）: 体の点で足まで見えている候補は全身なので伸ばさない（1:57.87 のmember_c: 奥にいて小さい全身を
    頭だけと見て、手前の人の背まで伸ばしていた。使用者「縦長すぎ、位置は正しい」）
    pth を直し（拾ったコマは G）、{道筋の番号: 枠} を返す"""
    P = BOX.shape[1]; glb = {}; i = 0
    while i < len(pth):
        if pth[i] != H: i += 1; continue
        e = i
        while e < len(pth) and pth[e] == H: e += 1
        if T[ks[e - 1]] - T[ks[i]] >= run:
            prev = ([float(v) for v in BOX[ks[i - 1], pth[i - 1]]], T[ks[i - 1]]) if i > 0 else None
            nxt = ([float(v) for v in BOX[ks[e], pth[e]]], T[ks[e]]) if e < len(pth) else None

            def near(b, ref, dt):
                w_, h_ = ref[2] - ref[0], ref[3] - ref[1]; r = speed * h_ * abs(dt)
                return abs((b[0] + b[2]) / 2 - (ref[0] + ref[2]) / 2) <= w_ + r and abs(b[3] - ref[3]) <= 0.5 * h_ + r
            for q in range(i, e):
                k = ks[q]; best = None
                for m in np.where(ok[k] & (C[k] >= c_min) & (use[k] if use is not None else True))[0]:
                    b_ = [float(v) for v in BOX[k, m]]
                    if free is not None and not free(b_, k): continue
                    if prev and not near(b_, prev[0], T[k] - prev[1]): continue
                    if nxt and not near(b_, nxt[0], nxt[1] - T[k]): continue
                    if best is None or C[k, m] > best[0]: best = (float(C[k, m]), b_, int(m))
                if best:
                    b_ = best[1]; r_ = prev[0] if prev else (nxt[0] if nxt else b_)
                    rh_ = r_[3] - r_[1]; rw_ = r_[2] - r_[0]
                    # 2026-12-06 改善（遠近感）: 過去の自分の枠 r_ は手前/奥が違うため、同コマの上端が近い候補の高さ中央値を上限にする
                    sk = BOX[k][ok[k]]
                    if len(sk):
                        sh = sk[:, 3] - sk[:, 1]
                        near_s = np.abs(sk[:, 1] - b_[1]) <= 0.15 * sh
                        ref_h = float(np.median(sh[near_s] if near_s.any() else sh))
                        if ref_h < rh_:
                            rw_ = rw_ * (ref_h / max(rh_, 1.0)); rh_ = ref_h
                    if (b_[3] - b_[1]) < short * rh_ and not (feet is not None and feet[k, best[2]]):
                        cx_ = (b_[0] + b_[2]) / 2; b_ = [cx_ - rw_ / 2, b_[1], cx_ + rw_ / 2, b_[1] + rh_]
                    pth[q] = G; glb[q] = b_; prev = (b_, T[k])
        i = e
    return glb


def foot_behind(boxes, outside, ks, pth, BOX, ok, H, margin=0.1, G=None):
    """まとめて決める.py --foot-behind（2026-12-06 採用の記録 27）: 隠れている人は、隠している人より奥にいる。隠れているコマの枠を、
    隠した人（枠がいちばん重なる見えている候補、cover ≥ 0.3）の足元より margin×背 だけ上になるまで上へずらす（大きさは変えない）。
    2026-12-06 改善: 一瞬見えた枠（G）は頭（上端）が実際に見えているため、上端は動かさず下端だけを lim に抑える（C4・C6 の縦伸び防止）。
    boxes を直し、ずらしたコマ数を返す"""
    n_ = 0; P = BOX.shape[1]
    for i, (k, n) in enumerate(zip(ks, pth)):
        if (n != H and (G is None or n != G)) or boxes[i] is None or outside[i] is not None: continue
        hb = boxes[i]; hh = hb[3] - hb[1]
        v, m = max(((cover(hb, BOX[k, m]), m) for m in range(P) if ok[k, m] and (n == H or iou(hb, BOX[k, m]) < 0.85)), default=(0.0, -1))
        if v < 0.3: continue
        lim = float(BOX[k, m][3]) - margin * hh
        if hb[3] > lim:
            if n == H:
                boxes[i] = [hb[0], hb[1] - (hb[3] - lim), hb[2], lim]; n_ += 1
            elif lim > hb[1] + 0.3 * hh:
                boxes[i] = [hb[0], hb[1], hb[2], lim]; n_ += 1
    return n_


def follow_hider(boxes, outside, ks, pth, BOX, ok, H, thr=0.3, jump=0.0, jump_x=None, G=None, front=None, by_cover=False, start_cover=0.0):
    """まとめて決める.py --follow-hider（2026-12-05 使用者の決まり）: 隠れている区間の始めのコマで、直前に見えていた本人の枠に一番重なる
    見えている候補（重なり ≥ thr）を「隠した人」とし、隠れている間は前のコマの隠した人の枠と一番重なる候補（≥ thr）として追い続ける。
    本人の枠は隠れ始めの横のずれ（足元の真ん中の x）と足元の高さの差を保ち、大きさは直前の本人の枠。見失ったら前後をつなぐ予測のまま。
    2026-12-06（採用の記録 27）: 直前が一瞬見えた所（pth == G）なら、隠した人は本人の枠をいちばん多く覆う見えている候補（本人の続きの候補は除く）。
    jump_x: 見失いの左右（足元の真ん中）だけの倍（None なら jump と同じ）。
    front（製品で足した。2026-12-06）: 隠した人は本人より手前にいるはず。隠れ始めに選ぶ隠した人は、足元が本人の足元より背の front 倍以上
    手前（画面の下）の候補だけにする（2:24 のmember_i: 足元が同じ高さのmember_dを選んでいたが、本当は手前のmember_lの後ろ）。None＝見ない
    by_cover（製品で足した。2026-12-06）: 隠れ始めの隠した人を、重なり（IoU）ではなく本人の枠をいちばん多く覆う候補にする（一瞬の後と同じ決め方）
    start_cover（夜間 2026-12-08 ゴール後 1。0＝見ない）: 隠れ始めのコマで、重なり（IoU）が thr に届かないか、選んだ人の足元が本人より
    背の 5% 以上手前でない（本人を隠せない。本人の続きの弱い候補など）とき、足元が本人より背の 5% 以上手前で本人の枠を start_cover 以上覆う
    候補がいれば、その人を隠した人にする（2:25.73 のmember_i: 重なりがいちばん大きいのは本人の弱い候補（足元が同じ高さ）で次のコマで見失い、
    前後をつなぐ予測のままmember_lの左に残った。member_lは覆う 0.45・IoU 0.28）
    boxes は変えず、{コマ: 隠した人の後ろの枠} を返す。SAMURAI を使わなかったコマだけ、最後に置き換える（SAMURAI の判定は今の予測の枠で行う）"""
    fh = {}; P = BOX.shape[1]
    for i in range(1, len(boxes)):
        if pth[i] != H or pth[i - 1] == H or outside[i] is not None or boxes[i - 1] is None: continue
        ob = [float(v) for v in boxes[i - 1]]; hb = None; q = i
        while q < len(boxes) and pth[q] == H and outside[q] is None:
            k = ks[q]; ref = ob if hb is None else hb
            okf = ok[k] if hb is not None or front is None else ok[k] & (BOX[k, :, 3] >= ob[3] + front * (ob[3] - ob[1]))
            if hb is None and G is not None and pth[i - 1] == G:
                own = -1  # 一瞬見えた枠が候補そのものなら、次のコマでその枠にいちばん重なる候補は本人の続き（2:32 のmember_i）なので除く
                if any(ok[ks[i - 1], m_] and iou(ob, BOX[ks[i - 1], m_]) >= 0.7 for m_ in range(P)):
                    vo, own = max(((iou(ob, BOX[k, m_]), m_) for m_ in range(P) if ok[k, m_]), default=(0.0, -1))
                    if vo < 0.3: own = -1
                v, m = max(((cover(ob, BOX[k, m_]), m_) for m_ in range(P) if okf[m_] and m_ != own), default=(0.0, -1))
            elif hb is None and by_cover is True:
                v, m = max(((cover(ob, BOX[k, m]), m) for m in range(P) if okf[m]), default=(0.0, -1))
            else:
                v, m = max(((iou(ref, BOX[k, m]), m) for m in range(P) if okf[m]), default=(0.0, -1))
                if hb is None and by_cover == "front" and m >= 0:
                    # 重なりがいちばん大きい人の足元が本人と同じ高さ（背の 5% 以内）で、本人の枠をそれ以上（50% 以上）覆う人が手前（背の 10% 以上下）に
                    # いれば、手前の人を隠した人にする（同じ高さに並んだ人は本人を隠せない。2:24 のmember_i: member_dではなくmember_l）
                    bh_ = ob[3] - ob[1]
                    if abs(BOX[k, m][3] - ob[3]) < 0.05 * bh_:
                        c1 = cover(ob, BOX[k, m])
                        fr = [(cover(ob, BOX[k, m_]), m_) for m_ in range(P) if okf[m_] and BOX[k, m_][3] - ob[3] >= 0.1 * bh_]
                        fr = [x for x in fr if x[0] >= max(c1, 0.5)]
                        if fr: v, m = max(fr)
            if hb is None and start_cover > 0:
                bh_ = ob[3] - ob[1]
                if v < thr or (m >= 0 and BOX[k, m][3] < ob[3] + 0.05 * bh_):  # 届かない、または選んだ人が本人より手前でない（本人を隠せない）
                    fc = [(cover(ob, BOX[k, m_]), m_) for m_ in range(P) if okf[m_] and BOX[k, m_][3] >= ob[3] + 0.05 * bh_]
                    if fc and max(fc)[0] >= start_cover: v, m = max(thr, v), max(fc)[1]
            if v < thr: break
            nb = [float(x) for x in BOX[k, m]]
            if hb is not None and jump and (abs(nb[3] - hb[3]) > jump * bh or abs((nb[0] + nb[2]) / 2 - (hb[0] + hb[2]) / 2) > (jump if jump_x is None else jump_x) * bh): break  # 別の人に移った
            if hb is None:
                dx = (ob[0] + ob[2]) / 2 - (nb[0] + nb[2]) / 2; dy = ob[3] - nb[3]; bw, bh = ob[2] - ob[0], ob[3] - ob[1]
            hb = nb; cx = (hb[0] + hb[2]) / 2 + dx; bot = hb[3] + dy
            fh[q] = [cx - bw / 2, bot - bh, cx + bw / 2, bot]; q += 1
    return fh


def end_blend(filled, fh, outside, pth, H, sam_used, retro=0.5):
    """夜間 2026-12-08 ゴール後 1（--hider-end-blend）: 隠れている区間の全部のコマで隠した人の後ろに付いていき（SAMURAI を使ったコマが無い）、
    区間の次のコマで見えているなら、最後に付いていった枠と見えた枠の差（足元の真ん中の x と下端）を、区間の中で直線に配る
    （隠れ始めの足元の差を保つだけでは、隠れている間に本人が隠した人に対して前後・左右に動いた分が入らない。2:35.00 のmember_i:
    2:32.07 から 10 秒member_jの後ろに付いていき、足元が 30 px ほど奥のまま）。差が見えた枠の背の retro 倍以上（遡って訂正する所）は配らない。
    filled を直し、直したコマ数を返す"""
    n_ = 0; K = len(filled); q = 0
    while q < K:
        if pth[q] != H or outside[q] is not None: q += 1; continue
        e = q
        while e < K and pth[e] == H and outside[e] is None: e += 1
        if e < K and outside[e] is None and filled[e] is not None and all(x in fh and x not in sam_used for x in range(q, e)):
            g = filled[e]; f_ = filled[e - 1]; h_ = max(g[3] - g[1], 1.0)
            dcx = (g[0] + g[2]) / 2 - (f_[0] + f_[2]) / 2; dbt = g[3] - f_[3]
            if np.hypot(dcx, dbt) < retro * h_:
                for x in range(q, e):
                    w_ = (x - q + 1) / (e - q + 1); b = filled[x]
                    filled[x] = [b[0] + w_ * dcx, b[1] + w_ * dbt, b[2] + w_ * dcx, b[3] + w_ * dbt]; n_ += 1
        q = e
    return n_


def persp_fix(filled, keys, ks, BOX, strong, feet, sd_max=15.0, max_shift=0.2, min_n=6):
    """2026-12-08 朝（--hider-persp）: 隠した人に付いていく枠（keys のコマ）の下端を、遠近に合わせる。そのコマで足まで見えている確かな人の
    「下端の y → 枠の高さ」を直線で当てはめ（ばらつき sd_max px 以下・min_n 人以上・傾きが正のときだけ）、本人の枠の高さに合う下端へ、
    背の max_shift 倍までずらす（2:35.00 のmember_i: 隠れ始めの足元の差を 10 秒保ち 18 px 上だった。使用者「もう少し下」。見込みは 708、答え 700〜716）。
    filled を直し、直したコマ数を返す"""
    n_ = 0
    for q in keys:
        b = filled[q]
        if b is None: continue
        k = ks[q]; m = strong[k] & feet[k] & np.isfinite(BOX[k]).all(-1)
        if m.sum() < min_n: continue
        y = BOX[k, m, 3]; h = BOX[k, m, 3] - BOX[k, m, 1]
        sl, c = np.polyfit(y, h, 1)
        if sl <= 0.2 or np.std(h - (sl * y + c)) > sd_max: continue
        hh = b[3] - b[1]; bot = (hh - c) / sl
        d = float(np.clip(bot - b[3], -max_shift * hh, max_shift * hh))
        if abs(d) < 1: continue
        filled[q] = [b[0], b[1] + d, b[2], b[3] + d]; n_ += 1
    return n_


def behind_one(boxes, outside, ks, pth, BOX, ok, H):
    """まとめて決める.py --behind-one（2026-12-05 使用者の決まり）: 隠れている間、予測の枠に 30% 以上重なり、足元がほぼ同じか手前の
    候補（前にいる人）が1人だけなら、予測の真ん中が前の人の幅（端から25%ずつ内側）の外にあるときだけ、幅の中までいちばん少しだけ
    横に動かし、足元をその人より少し奥にする。2人以上なら前後をつなぐ予測のまま。boxes を直し、動かしたコマ数を返す"""
    n_ = 0
    for i, (k, m0) in enumerate(zip(ks, pth)):
        if m0 != H or boxes[i] is None or outside[i] is not None: continue
        hb = boxes[i]; hh = hb[3] - hb[1]
        front = [BOX[k, m] for m in range(BOX.shape[1]) if ok[k, m] and cover(hb, BOX[k, m]) >= 0.3 and BOX[k, m][3] >= hb[3] - 0.15 * hh]
        if len(front) != 1: continue
        f_ = front[0]; hw = (hb[2] - hb[0]) / 2; xc0 = (hb[0] + hb[2]) / 2
        xc = min(max(xc0, f_[0] + 0.25 * (f_[2] - f_[0])), f_[2] - 0.25 * (f_[2] - f_[0]))
        if abs(xc - xc0) < 1: continue  # すでに前の人の幅の中（1:48 は前後をつなぐ予測の方が合っていた）
        bot = min(hb[3], f_[3] - 0.03 * (f_[3] - f_[1]))
        boxes[i] = [float(xc - hw), float(bot - hh), float(xc + hw), float(bot)]; n_ += 1
    return n_


def drop_empty(boxes, outside, ks, pth, BOX, ok, H, sam_used=()):
    """まとめて決める.py --drop-empty（2026-12-05 使用者が採用）: SAMURAI を使わなかった隠れているコマで、枠が見つかった人の誰とも
    10% 以上重ならなければ、枠を置かない（隠している人がいない。3:00 のmember_gのように誰もいない床に枠が出ていた）。boxes を直し、根拠なしの並びを返す"""
    empty = [False] * len(boxes)
    for i, (k, m0) in enumerate(zip(ks, pth)):
        if m0 != H or boxes[i] is None or outside[i] is not None or i in sam_used: continue
        if max([cover(boxes[i], BOX[k, m]) for m in range(BOX.shape[1]) if ok[k, m]], default=0.0) < 0.1:
            boxes[i] = None; empty[i] = True
    return empty


def contain(hb, sb, lower=False):
    """SAMURAI の枠が収まるまで本番の大きさの四角を横にずらし、上下にはみ出していれば広げる（まとめて決める.py の --sam-mode contain）。
    lower=False（まとめて決める.py --no-sam-lower。2026-12-06 採用の記録 27）: 足元（下の端）は広げない（2:13.97 のmember_aで、SAMURAI が前の人の脚まで囲んだ）"""
    if sb[2] - sb[0] >= hb[2] - hb[0]: dx = (sb[0] + sb[2]) / 2 - (hb[0] + hb[2]) / 2
    elif sb[0] < hb[0]: dx = sb[0] - hb[0]
    elif sb[2] > hb[2]: dx = sb[2] - hb[2]
    else: dx = 0.0
    return [hb[0] + dx, min(hb[1], sb[1]), hb[2] + dx, max(hb[3], sb[3]) if lower else hb[3]]


def sam_reject(hb, sb, k, BOX, ok, C, far=1.5, wide=2.0, other=-9.0):
    """まとめて決める.py --sam-check（2026-12-05 使用者が採用）: SAMURAI が別の人に乗り移ったらしい枠か。
    hb は予測の枠、sb は SAMURAI の枠。理由（"遠い"・"広い"・"別の人"）か None を返す"""
    hw_ = max(1.0, hb[2] - hb[0])
    if abs((sb[0] + sb[2]) / 2 - (hb[0] + hb[2]) / 2) > far * hw_: return "遠い"
    if (sb[2] - sb[0]) > wide * hw_: return "広い"
    if any(ok[k, m] and cover(sb, BOX[k, m]) >= 0.9 and C[k, m] < other for m in range(BOX.shape[1])): return "別の人"
    return None


def crop_ok(box, W, H):
    """人の見分け.ReID._crop が特徴を作れる四角か（まとめて決める.py は --sam-comp −9 のとき、特徴が作れるかだけで SAMURAI を使うか決めていた）"""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    return not (x1 - x0 < 4 or y1 - y0 < 8)


def sure_of(C, BOX, ks, path, P, thr, same="iou", weak=None):
    """確か: 競りが thr 以上で、同じ人が続いている。same="index" は本番（13本の並び。番号が同じ）、"iou" は製品（前の候補と 0.3 以上重なる）。
    weak (K,P): 弱い候補から続いているときは「続いている」としない（弱い候補は確かめられていないので。2026-12-06 採用の記録 25）"""
    out = []
    for i, (k, n) in enumerate(zip(ks, path)):
        if n >= P or C[k, n] < thr: out.append(False); continue
        if i == 0: out.append(True); continue
        pn = path[i - 1]
        if weak is not None and pn < P and weak[ks[i - 1], pn]: out.append(False); continue
        if same == "index": out.append(pn == n)
        else: out.append(bool(pn < P and iou(BOX[ks[i - 1], pn], BOX[k, n]) >= 0.3))
    return out


def samurai_boxes(path_json, T, near=True, obj_min=1.0):
    """SAMURAI の結果を、コマの時刻 T に合わせる（0.05秒以内。まとめて決める.py と同じ）。
    near=True（2026-12-06 A7）: 2か所を塗ったときは前の位置に近い方の枠（box_近い方）を使う。
    obj_min（2026-12-06 A7、採用の記録 23）: 同じ読み区間内で「物の値（object_score_logits）」が obj_min より下がったら、
      その区間が終わるまで SAMURAI を信じない（None にする）。−9 以下で無効"""
    SJ = json.load(open(path_json)); ST = np.array(SJ["t"]); SB = [None] * len(T)
    if not len(ST): return SB
    src = SJ.get("box_近い方") if near and SJ.get("box_近い方") else SJ["box"]
    vals = SJ.get("watch", {}).get("物の値")
    use = list(src)
    if obj_min > -9 and vals is not None and len(vals) == len(use):
        lost = False
        for j in range(len(use)):
            if j > 0 and ST[j] - ST[j - 1] > 0.5: lost = False  # 新しい読み区間
            v = vals[j]
            if v is not None and v < obj_min: lost = True
            if lost: use[j] = None
    for k in range(len(T)):
        j = int(np.argmin(abs(ST - T[k])))
        if abs(ST[j] - T[k]) <= 0.05 and use[j]: SB[k] = use[j]
    return SB


# ---------------------------------------------------------------- 作品向け
def cand_map(w, cands, Z, base="人.npz", thr=0.9):
    """人.npz の (k, j) を、候補のファイル Z の (k, j) に写す関数を返す（写せなければ None）。
    時刻のいちばん近いコマ（0.05秒以内）で、枠が同じ（1px 以内）ならそのまま、違えば枠の重なりがいちばん大きい（≥ thr）候補。
    人_低め_0.02.npz は確からしさ 0.3 以上の候補が 人.npz と同じ番号で前に並ぶので、そのままになる"""
    if cands == base or not w.path(base).exists(): return lambda k, j: (int(k), int(j))
    Zb = np.load(w.path(base)); Tb, Bb = Zb["t"], Zb["box"]; Tc, Bc, Nc = Z["t"], Z["box"], Z["n"]
    stat = {"そのまま": 0, "取り直した": 0, "写せない": 0}

    def f(k, j):
        k2 = int(np.argmin(np.abs(Tc - Tb[k])))
        if abs(Tc[k2] - Tb[k]) > 0.05: stat["写せない"] += 1; return None
        b = Bb[k, j]
        if j < Bc.shape[1] and np.isfinite(Bc[k2, j]).all() and np.abs(Bc[k2, j] - b).max() <= 1: stat["そのまま"] += 1; return (k2, int(j))
        m = int(Nc[k2])
        if not m: stat["写せない"] += 1; return None
        v = iou_mat(b[None], Bc[k2, :m])[0]; j2 = int(np.argmax(v))
        if v[j2] < thr: stat["写せない"] += 1; return None
        stat["取り直した"] += 1; return (k2, j2)
    f.stat = stat
    return f


def load_names(w, a, samples):
    if w.names(): return [n for n, _ in w.names()]
    if a.names_from:
        d = json.load(open(a.names_from))
        if "dancers" in d: return [x["name"] for x in d["dancers"]]
        if "名前" in d: return [x[0] if isinstance(x, list) else x for x in d["名前"]]
    return list(samples)


def registry_cands(w):
    """登録.json → 仲間.json → かたまり.json で、名前ごとの (k, j) の並び。無ければ {}"""
    if not w.path("登録.json").exists(): return {}
    R = json.load(open(w.path("登録.json")))["名前"]
    G = {g["番号"]: g["かたまり"] for g in json.load(open(w.path("仲間.json")))["仲間"]}
    TL = {t["番号"]: t["コマ"] for t in json.load(open(w.path("かたまり.json")))["かたまり"]}
    # 3.5 の答えで付け替えたかたまり（登録.json の「かたまり」: 番号 → 名前 か 分からない・2人・隠れている）は、仲間の名前より優先する
    OV = {int(k): v for k, v in (json.load(open(w.path("登録.json"))).get("かたまり") or {}).items()}
    out = {n: [tuple(c) for g in gs for tr in G.get(g, []) if tr not in OV for c in TL.get(tr, [])] for n, gs in R.items()}
    for tr, n in OV.items():
        if n in out: out[n] += [tuple(c) for c in TL.get(tr, [])]
    return out


def same_hits(paths, names, P):
    """同じ候補（同じ (k, j)）を、2人とも「見えている」で指しているコマ: [(k, j, a, b)]（2026-12-05 S15: 重なり ≥ 0.5 だけで数えると、
    前後に重なって立っているだけの別の候補が約半分入る）"""
    K = len(next(iter(paths.values()))); hits = []
    for k in range(K):
        u = {}
        for n in names:
            m = paths[n][k]
            if m < P: u.setdefault(m, []).append(n)
        for m, ns in u.items():
            for x in range(len(ns)):
                for y in range(x + 1, len(ns)): hits.append((k, m, ns[x], ns[y]))
    return hits


def group_hits(hits, gap=6):
    """同じ2人で、gap コマ以内に続くものを1つの区間にまとめる（S15 の fix.py と同じ）"""
    gs = []
    for k, m, x, y in hits:
        g = next((g for g in gs if g["p"] == (x, y) and k - g["k1"] <= gap), None)
        if g: g["k1"] = k; g["km"].append((k, m))
        else: gs.append({"p": (x, y), "k0": k, "k1": k, "km": [(k, m)]})
    return gs


def collisions(paths, names, BOX, P, thr=0.5):
    """2人とも見えていて、枠の重なりが thr 以上のコマ（全員の結果を確かめる.py と同じ数え方）: [(k, a, b, 重なり)]"""
    K = BOX.shape[0]; hits = []
    for k in range(K):
        vis = [(n, paths[n][k]) for n in names if paths[n][k] < P]
        for x in range(len(vis)):
            for y in range(x + 1, len(vis)):
                v = iou(BOX[k, vis[x][1]], BOX[k, vis[y][1]])
                if v >= thr: hits.append((k, vis[x][0], vis[y][0], round(float(v), 2)))
    return hits


# ---------------------------------------------------------------- 夜間 2026-12-06 Task 2（使用者の意見 A）: 名前の無い人の枠
def free_strong(paths, names, BOX, ok, det, khi, P, thr=0.3, dup=0.5, vis_iou=0.5):
    """名前の無い確かな候補（答えで測る.py の strong_free と同じ決め方）: 確からしさ thr 以上・二重でない（kp_same_hi < dup）・
    だれの道筋にも選ばれていない・だれの「見えている」枠とも vis_iou 以上重ならない候補 (K,P) bool"""
    K = BOX.shape[0]
    fr = ok & (det >= thr) & (khi < dup)
    for k in range(K):
        used = [paths[n][k] for n in names if paths[n][k] < P]
        if not used: continue
        fr[k, used] = False
        fr[k] &= ~(iou_mat(BOX[k], BOX[k, used]).max(1) >= vis_iou)
    return fr


def free_tracks(fr, BOX, link_iou=0.3):
    """名前の無い確かな候補を、続くコマで枠が link_iou 以上重なるものどうしでつなぐ（重なりの大きい順に1対1）。[[(k, j), ...], ...]"""
    K = fr.shape[0]; tracks = []; open_ = {}
    for k in range(K):
        js = [int(j) for j in np.where(fr[k])[0]]; new = {}
        if open_ and js:
            prev = list(open_)
            M = iou_mat(BOX[k - 1, prev], BOX[k, js])
            for x, y in sorted(((x, y) for x in range(len(prev)) for y in range(len(js))), key=lambda c: -M[c]):
                if M[x, y] < link_iou: break
                if prev[x] in new.values() or js[y] in new: continue
                ti = open_[prev[x]]; tracks[ti].append((k, js[y])); new[js[y]] = prev[x]
        nxt = {}
        for j in js:
            if j in new: nxt[j] = open_[new[j]]
            else: tracks.append([(k, j)]); nxt[j] = len(tracks) - 1
        open_ = nxt
    return tracks


def free_assign(paths, names, C, BOX, T, tracks, P, min_len=3, c_min=0.05, speed=0.5, S=None, idx=None, cap=0.3, floor=None):
    """名前の無い確かな候補のつながり（free_tracks）を、その間ずっと「隠れている・画面の外」（道筋 H）の人に当て直す。
    その人らしさ（競り C、つながりの平均）≥ c_min、前後に見えた所から動ける範囲（枠の幅 ＋ 背×speed×経った秒数。glimpse と同じ）の中。
    競りの高い組から1対1で決める。paths を直し、({名前: 当て直したコマの集まり}, 当てなかったつながりの記録) を返す"""
    H = P; got = {n: set() for n in names}; pairs = []; n_gate = 0; diag = {}; free_assign.diag = diag

    def near(b, ref, dt):
        w_, h_ = ref[2] - ref[0], ref[3] - ref[1]; r = speed * h_ * abs(dt)
        return abs((b[0] + b[2]) / 2 - (ref[0] + ref[2]) / 2) <= w_ + r and abs(b[3] - ref[3]) <= 0.5 * h_ + r
    for ti, tr in enumerate(tracks):
        if len(tr) < min_len: continue
        k0, k1 = tr[0][0], tr[-1][0]; elig = []
        for n in names:
            pn = paths[n]
            if any(pn[k] != H for k, _ in tr): continue
            kb = next((k for k in range(k0 - 1, -1, -1) if pn[k] < P), None)
            ka = next((k for k in range(k1 + 1, len(pn)) if pn[k] < P), None)
            sc = float(np.mean([C[n][k, j] for k, j in tr]))
            dg = diag.setdefault(ti, {})
            if kb is None and ka is None: dg[n] = "前後とも見えない"; continue
            if kb is not None and not near(BOX[tr[0][0], tr[0][1]], BOX[kb, pn[kb]], T[k0] - T[kb]): dg[n] = "前に見えた所から遠い（競り %.2f）" % sc; continue
            if ka is not None and not near(BOX[tr[-1][0], tr[-1][1]], BOX[ka, pn[ka]], T[ka] - T[k1]): dg[n] = "後に見えた所から遠い（競り %.2f）" % sc; continue
            elig.append(n); n_gate += 1
            if S is None:
                dg[n] = "競り %.2f" % sc
                if sc >= c_min: pairs.append((sc, ti, n))
        if S is not None:  # --free-ex gate: 競りの相手は、このつながりであり得る人（ずっと隠れていて動ける範囲の中）だけ
            for n in elig:
                ot = [idx[m] for m in elig if m != n]
                v = [cap if not ot else float(np.clip(S[k, j, idx[n]] - S[k, j, ot].max(), -1, cap)) for k, j in tr]
                sc = float(np.mean(v)); fl = float(np.mean([C[n][k, j] for k, j in tr]))
                diag[ti][n] = "競り（あり得る %d人の中） %.2f・見えていない全員の中 %.2f" % (len(elig), sc, fl)
                if sc >= c_min and (floor is None or fl >= floor): pairs.append((sc, ti, n))
    free_assign.stat = {"ずっと隠れていて動ける範囲の中の組（つながり×人）": n_gate, "競りも通った組": len(pairs)}
    used_t = set(); log = []
    for sc, ti, n in sorted(pairs, reverse=True):
        tr = tracks[ti]
        if ti in used_t or any(k in got[n] for k, _ in tr): continue
        if any(paths[n][k] != H for k, _ in tr): continue
        for k, j in tr: paths[n][k] = j; got[n].add(k)
        used_t.add(ti); log.append({"名前": n, "t0": round(float(T[tr[0][0]]), 2), "t1": round(float(T[tr[-1][0]]), 2), "コマ": len(tr), "競り": round(sc, 3)})
    return got, used_t, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--names", default=None, help="この人だけ決め直す（5.5 のあと）。ほかの人は今の {名前}_追跡.json のまま")
    ap.add_argument("--names-file", default=None, help="決め直す人を JSON の「名前」から取る（作品のフォルダの中。例 決め直す.json。new.html の 5.5 のボタンが使う）")
    ap.add_argument("--samples", default="見本.json", help="見本（作品のフォルダの中の名前）")
    ap.add_argument("--names-from", default=None, help="設定.json に名前が無いとき、名前を取る JSON（dancers[].name か 名前）")
    ap.add_argument("--out-dir", default=None, help="出力の場所（作品のフォルダの中。既定は作品のフォルダそのもの）")
    ap.add_argument("--samurai", choices=["none", "auto", "reuse"], default="auto",
                    help="none=使わない、auto=隠れている区間を SAMURAI で読む（../.venv_samurai、GPU）、reuse=前に読んだもの（追跡の途中/{名前}_SAMURAI_隠れ.json）を使う")
    ap.add_argument("--switch", type=float, default=0.3); ap.add_argument("--hide-cost", type=float, default=0.03)
    ap.add_argument("--sure", type=float, default=0.05); ap.add_argument("--hair", type=float, default=0.5)
    ap.add_argument("--outside", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--exit-out", action=argparse.BooleanOptionalAction, default=True, help="最後まで戻ってこない隠れている区間は、端でなくても「画面の外（戻らない）」にする（まとめて決める.py と同じ）")
    ap.add_argument("--behind-one", action=argparse.BooleanOptionalAction, default=True, help="隠れている間、前にいる人が1人だけなら、その人の真後ろに置く（まとめて決める.py と同じ）")
    ap.add_argument("--drop-empty", action=argparse.BooleanOptionalAction, default=True, help="見つかった人の誰とも重ならない「隠れている」の枠は置かない（まとめて決める.py と同じ）")
    ap.add_argument("--sam-comp", type=float, default=-9.0, help="まとめて決める.py と同じ（−9 なら、特徴が作れる SAMURAI の枠はすべて使う）")
    ap.add_argument("--sam-check", action=argparse.BooleanOptionalAction, default=True, help="SAMURAI が別の人に乗り移ったらしい枠は使わない（まとめて決める.py と同じ）")
    ap.add_argument("--sam-far", type=float, default=1.5, help="予測の枠の真ん中から、予測の幅のこの倍より離れた SAMURAI の枠は使わない（まとめて決める.py と同じ）")
    ap.add_argument("--sam-wide", type=float, default=2.0, help="予測の幅のこの倍より広い SAMURAI の枠は使わない（まとめて決める.py と同じ）")
    ap.add_argument("--sam-other", type=float, default=-9.0, help="SAMURAI の枠が 90%% 以上入っている候補の競りがこれより低いなら使わない。既定 −9＝使わない（まとめて決める.py と同じ）")
    ap.add_argument("--sam-near", action=argparse.BooleanOptionalAction, default=True, help="2026-12-06 A7: 2か所を塗ったときは前の位置に近い方の枠（box_近い方）を使う")
    ap.add_argument("--sam-obj-min", type=float, default=-9.0, help="2026-12-06 A7: 同じ読み区間内で SAMURAI の「物の値」がこの値より下がったら、その区間の残りは信じない（既定 −9 で無効。1.0/0.0 はmember_jの 1:35・1:38 を切ってしまい悪化）")
    ap.add_argument("--follow-hider", action=argparse.BooleanOptionalAction, default=True, help="隠れている間、隠れ始めに本人を隠した人の後ろに付いていく（まとめて決める.py と同じ）")
    ap.add_argument("--hider-iou", type=float, default=0.3, help="隠した人を決める・追い続けるときの重なりの下限（まとめて決める.py と同じ）")
    ap.add_argument("--hider-jump", type=float, default=0.2, help="2026-12-06 採用（2:40 のmember_aで、隠した人の枠が前の大きな枠に移り、本人の枠が足元ごと手前へ飛んだ）。隠した人の足元が1コマで本人の背のこの倍より動いたら見失う。0＝見ない（まとめて決める.py と同じ）")
    ap.add_argument("--hider-front", type=float, default=None, help="隠れ始めに選ぶ隠した人は、足元が本人より背のこの倍以上手前の候補だけ（製品で足した。2:24 のmember_i）。省く＝見ない")
    ap.add_argument("--hider-start-cover", type=float, default=0.4, help="夜間 2026-12-08 ゴール後 1（2026-12-08 朝 既定 0.4 に。採用の記録 67。0＝見ない）: 隠れ始めに重なり（IoU）が --hider-iou に届かなくても、"
                    "足元が本人より手前で本人の枠をこの割合以上覆う人を隠した人にする（2:25.73 のmember_i: member_lが覆う 0.45・IoU 0.28）")
    ap.add_argument("--retro-no-visible", type=float, default=0.5, help="2026-12-08 朝（既定 0.5。採用の記録 67。0＝切）: 遡り（--retro）の逆向きの枠が区間の頭まで届いて全部置き換えるとき、見えているほかの人の枠とこの重なり（IoU）以上のコマまでは置き換えない（隠れ始めで見えている人へ跳ばない。2:17.89 のmember_d）")
    ap.add_argument("--hider-end-blend", action=argparse.BooleanOptionalAction, default=True, help="夜間 2026-12-08 ゴール後 1（2026-12-08 朝 既定 入。採用の記録 67。--no-hider-end-blend で切）: 隠れている区間の全部で隠した人に付いていったとき、"
                    "見え直した枠との差（--retro 未満）を区間の中で直線に配る（2:35.00 のmember_i: 足元が奥のまま）")
    ap.add_argument("--hider-strong", action=argparse.BooleanOptionalAction, default=False, help="隠した人は弱い候補（一部しか見えない人）から選ばない（製品で足した。2:24 のmember_iは自分の頭らしい弱い候補を隠した人にして右へずれた）")
    ap.add_argument("--hider-cover", choices=["no", "yes", "front"], default="front", help="隠れ始めの隠した人の決め方（製品で足した）。no=重なり（IoU）がいちばん大きい人（本番と同じ）、yes=本人の枠をいちばん多く覆う人、"
                    "front=重なりがいちばん大きい人の足元が本人と同じ高さなら、本人の枠をそれ以上覆う手前の人")
    ap.add_argument("--hider-jump-x", type=float, default=0.5, help="--hider-jump の左右（足元の真ん中）だけの倍（まとめて決める.py と同じ。2:32 のmember_iでmember_jを 0.7秒で見失った）")
    # 一瞬見える所・隠れている人の足元（2026-12-06 まとめて決める.py に入った直し。採用の記録 27）
    ap.add_argument("--glimpse", action=argparse.BooleanOptionalAction, default=True, help="長い隠れている区間の中で、本人らしい候補が短く現れたら「見えている（一瞬）」として拾い直す（確かにはしない。まとめて決める.py と同じ）")
    ap.add_argument("--glimpse-c", type=float, default=0.08, help="拾う候補のその人らしさ（競り。弱い候補の点数ではなく、ふつうの競り）の下限")
    ap.add_argument("--glimpse-ex", action=argparse.BooleanOptionalAction, default=False, help="一瞬の候補の競りは、そのコマでほかの所に「見えている・確か」の人を相手から除いて測る（弱い候補の点数と同じ考え方。製品で足した）")
    ap.add_argument("--glimpse-weak", action=argparse.BooleanOptionalAction, default=True, help="弱い候補（一部しか見えない人）も一瞬の候補にする（本番は 人_低め_0.02.npz の候補を足している）")
    ap.add_argument("--glimpse-det", type=float, default=0.05, help="一瞬の候補の人らしさ（検出の確からしさ）の下限（まとめて決める.py の足す候補と同じ）")
    ap.add_argument("--glimpse-run", type=float, default=1.0, help="この秒数以上の隠れている区間の中だけ探す")
    ap.add_argument("--glimpse-speed", type=float, default=0.5, help="前後に見えた所から、枠の幅 ＋ 背のこの倍×経った秒数 より離れた候補は拾わない")
    ap.add_argument("--glimpse-short", type=float, default=0.7, help="拾った枠の高さが、前に見えた本人の枠のこの倍より低ければ、上の端から本人の大きさに伸ばす")
    ap.add_argument("--glimpse-feet-keep", action=argparse.BooleanOptionalAction, default=True, help="2026-12-08（既定 入。採用の記録 69。--no-glimpse-feet-keep で切）: 一瞬の候補が体の点で足まで見えていれば全身なので、--glimpse-short で伸ばさない（1:57.87 のmember_c）")
    ap.add_argument("--hider-persp", type=float, default=15.0, help="2026-12-08（既定 15。採用の記録 69。0＝切）: 隠した人に付いていく枠の下端を、そのコマの確かな人の「下端→高さ」の直線（ばらつきがこの px 以下のときだけ）で本人の高さに合う所へ、背の 0.2 倍までずらす（2:35.00 のmember_i）")
    ap.add_argument("--hider-persp-max", type=float, default=0.08, help="--hider-persp でずらす上限（背の倍。2026-12-08 既定 0.08。0.2 では g2 member_j・g49 member_iが崩れた）")
    ap.add_argument("--reappear-gate", type=float, default=0.0, help="2026-12-08 昼（0＝切）: SAMURAI で追えていた隠れ枠から、次のコマで見え直した枠の真ん中がこの倍×枠の幅より離れていたら（1 コマでは動けない）、その見え直しのつながり（次に隠れるまで）を選べないようにして全員を決め直す（最大 3 回。2:21.06 のmember_dが 350 px 右のmember_kの体へ飛んだ。A6-11）")
    ap.add_argument("--reappear-sam-only", action=argparse.BooleanOptionalAction, default=True, help="--reappear-gate の比べる元を、SAMURAI で追えた隠れ枠だけにする")
    ap.add_argument("--reappear-forbid", default="", help="（中で使う）--reappear-gate の 2 回目以降に読む、選べない (名前, コマ, 候補) の JSON")
    ap.add_argument("--reappear-pass", type=int, default=1, help="（中で使う）--reappear-gate の何回目か")
    ap.add_argument("--glimpse-taken", action=argparse.BooleanOptionalAction, default=True, help="ほかの人の「見えている・確か」の枠と重なる（≥0.5）候補は拾わない（製品はこの回の全員の結果で見る）")
    ap.add_argument("--foot-behind", action=argparse.BooleanOptionalAction, default=True, help="隠れている人の枠を、足元が隠した人の足元より --foot-margin×背 だけ奥になるまで上へずらす（まとめて決める.py と同じ）")
    ap.add_argument("--foot-margin", type=float, default=0.05, help="--foot-behind の奥行きの差（本人の背に対する割合）。本番は 0.1。製品は 0.05（0.1 では 2:09 のmember_jの足元が上がりすぎて、正解の位置のふつうの重なりで1秒外れた）")
    ap.add_argument("--sam-lower", action=argparse.BooleanOptionalAction, default=False, help="SAMURAI の contain で足元も下へ広げる（既定 --no-sam-lower。まとめて決める.py と同じ）")
    ap.add_argument("--dump", action="store_true", help="調べ用: 名前ごとに 追跡の途中/{名前}_調べ.npz（競り・弱い候補の点数・道筋・一瞬の印）を書く")
    ap.add_argument("--fix", action=argparse.BooleanOptionalAction, default=True, help="ぶつかりの直しをする")
    ap.add_argument("--fix-rounds", type=int, default=5); ap.add_argument("--fix-iou", type=float, default=0.5)
    ap.add_argument("--joint", choices=["none", "lagrange", "elim"], default="none",
                    help="A6 試し: 13人の同時割り当て（none=今まで通り独立ビタビ＋ぶつかり直し、lagrange=ラグランジュ緩和で合計点数最大の1対1割り当て、elim=他で確かな人を競りから除いて同時割り当て）")
    ap.add_argument("--joint-iters", type=int, default=15, help="--joint の反復回数")
    ap.add_argument("--joint-step", type=float, default=0.08, help="--joint の価格更新の初期ステップ幅")
    # 増えた候補（一部しか見えない人。2026-12-06 採用の記録 25）
    ap.add_argument("--cands", default="auto", help="候補のファイル（作品のフォルダの中）。auto＝人_低め_0.02.npz があればそれ、無ければ 人.npz"
                    "（2026-12-06 採用の記録 25 で採用）。材料（kp_same_hi など）が入っていれば、確からしさ --weak-thr 未満を「弱い候補」として重みを付ける")
    ap.add_argument("--weak", action=argparse.BooleanOptionalAction, default=True, help="弱い候補を使う（--no-weak なら弱い候補は選ばない）")
    ap.add_argument("--weak-thr", type=float, default=0.3, help="これより確からしさが低い候補は弱い候補（今の 人.npz のしきい値）")
    ap.add_argument("--weak-dup", type=float, default=0.5, help="より確かな候補と体の点がこの割合以上重なる弱い候補は二重として使わない")
    ap.add_argument("--weak-np-det", type=float, default=0.1, help="確からしさがこれ未満で、より確かな枠に入っていない（--weak-np-cover 未満）弱い候補は人でない物として使わない")
    ap.add_argument("--weak-np-cover", type=float, default=0.4)
    ap.add_argument("--weak-static", type=float, default=3.0, help="より確かな枠に入っていない弱い候補が、前後この秒数の間ずっと同じ所に出るなら使わない。0＝見ない")
    ap.add_argument("--weak-static-iou", type=float, default=0.6); ap.add_argument("--weak-static-frac", type=float, default=0.5)
    ap.add_argument("--weak-gain", type=float, default=0.2, help="弱い候補の点数 = −hide_cost ＋ gain × min(競り', cap) ＋ log × log(確からしさ/weak-thr)")
    ap.add_argument("--weak-cap", type=float, default=0.1); ap.add_argument("--weak-log", type=float, default=0.003)
    ap.add_argument("--weak-max-iou", type=float, default=0.0, help="2026-12-09 γ（0＝切）: 同じコマの確かな候補とこの重なり（IoU）以上の弱い候補は使わない（1:05.40 のmember_mの大きすぎる枠）")
    ap.add_argument("--weak-switch", type=float, default=0.15, help="隠れている ↔ 弱い候補 の乗り換えの減点（ほかは --switch の半分）")
    ap.add_argument("--weak-full", action=argparse.BooleanOptionalAction, default=True, help="弱い候補の枠は体全体の見込み（full_box）にする")
    ap.add_argument("--weak-extend", type=float, default=0.7, help="弱い候補の枠の高さが、近くの確かな候補の背のこの倍より低ければ下へ伸ばす。0＝しない")
    ap.add_argument("--weak-extend-own", action=argparse.BooleanOptionalAction, default=True,
                    help="2026-12-06: 自分の部位の長さで背を見込んだ枠（材料 full_how=1）は伸ばさない（2:35 のmember_kは遠くて小さいのに、近くの人の背まで伸びていた）")
    ap.add_argument("--weak-behind", action=argparse.BooleanOptionalAction, default=True,
                    help="2026-12-06: 弱い候補の足元が、その枠を隠している確かな候補の足元より手前なら、その人より少し奥にする")
    # 夜間 2026-12-06 Task 2（使用者の意見 A「人と認識された枠に名前が付いていないときの対処」）
    ap.add_argument("--free-names", action=argparse.BooleanOptionalAction, default=True,  # 2026-12-07 使用者が採用（採用の記録 35・39）
                    help="ぶつかりの直しの後、名前の無い確かな候補（確からしさ --free-det 以上・二重でない・だれも選ばず・見えている枠と 0.5 未満）のつながりを、"
                         "その間ずっと隠れている・画面の外の人に、競りと動ける範囲で当て直す（確かにはしない）。当てなかった枠は 名前の無い枠.json に")
    ap.add_argument("--free-upgrade", type=float, default=0.0, metavar="割合",
                    help="2026-12-07 試し（使用者の答え Q2）: 本人の弱い候補が、だれも選ばない確かな候補の中にこの割合以上入り、確かな方が背が高ければ乗り換える。0＝しない")
    ap.add_argument("--free-upgrade-hidden", choices=["allow", "skip"], default="allow",
                    help="夜間 2026-12-08: skip＝本人の弱い候補が、そのコマのほかの人の枠に半分以上入る（隠れている）なら乗り換えない"
                         "（0:57.42 隠れているmember_eが手前のmember_jの二重の枠へ乗り換わった件。採用の記録 55）")
    ap.add_argument("--free-upgrade-fill", action=argparse.BooleanOptionalAction, default=False,
                    help="夜間 2026-12-08 試し（記録 57）: 乗り換えたコマの隣で本人の候補が弱くないコマも、同じ確かな候補のつながりなら乗り換えて切れ目を無くす")
    ap.add_argument("--free-det", type=float, default=0.3);ap.add_argument("--free-dup", type=float, default=0.5)
    ap.add_argument("--free-c", type=float, default=0.05, help="当て直すつながりの競りの平均の下限")
    ap.add_argument("--free-ex", choices=["none", "sure", "hidden", "gate"], default="gate",
                    help="当て直すときの競りの相手。none=ふつうの競り、sure=そのコマで別の所に「見えている・確か」の人を除く（弱い候補の点数と同じ考え方）、"
                         "hidden=そのコマで見えている人は全員除く（見えている人は別の所にいるので、名前の無い枠は隠れている人のだれか。夜間の調べで sure でも競りがほとんどマイナスだった）、"
                         "gate=そのつながりであり得る人（その間ずっと隠れていて動ける範囲の中）どうしだけで競る（hidden でも遠くに隠れている人に負けていた）")
    ap.add_argument("--free-cap", type=float, default=0.3, help="--free-ex で相手がだれもいなくなるときの競り（と競りの上限）")
    ap.add_argument("--free-floor", type=float, default=0.0,  # 2026-12-07 採用（--free-names と一緒に）
                    help="--free-ex gate のとき、見えていない全員の中での競り（hidden の形）の平均もこの値以上の人だけに当てる（あり得る人が1人だけで見た目の根拠が無いのに当たるのを防ぐ）。省く＝見ない")
    ap.add_argument("--free-len", type=int, default=3, help="この数のコマ以上続くつながりだけ当て直す")
    ap.add_argument("--free-speed", type=float, default=0.5, help="前後に見えた所からの動ける範囲（--glimpse-speed と同じ形）")
    ap.add_argument("--hide-near-free", type=float, default=0.0,
                    help="夜間 2026-12-06 Task 3（意見 B）: ぶつかりの直しの後、「隠れている」コマで、その人の予測の位置（前後の見えた枠をつないだ所）に"
                         "名前の無い確かな候補が --hnf-iou 以上重なるなら、そのコマの隠れているの損をこの値だけ足して決め直す（ほかの人が選んだ候補は選べない）。0＝しない")
    ap.add_argument("--sudden-out", action=argparse.BooleanOptionalAction, default=False,
                    help="夜間 2026-12-06 Task 4（意見 C）: 直前0.5秒に確かに見えていて、ほかの人の見えている枠が直前の枠を --sudden-cover 以上覆わないのに隠れている区間（--sudden-min 秒以上）は「画面の外（急に消えた）」にする")
    ap.add_argument("--sudden-cover", type=float, default=0.3); ap.add_argument("--sudden-min", type=float, default=0.0)
    ap.add_argument("--retro", type=float, default=0.5,  # 2026-12-07 使用者が採用（採用の記録 38・39）
                    help="夜間 2026-12-06 Task 5（意見 D）: 隠れている区間の最後の枠と、見つかった枠の足元が、見つかった枠の背のこの倍以上離れていたら、"
                         "見つかった所から逆向きに隠した人の後ろを追い、前向きの枠といちばん近づくコマから後ろを逆向きの枠に置き換える。0＝しない")
    ap.add_argument("--hnf-c", type=float, default=None, help="--hide-near-free で、重なる名前の無い候補のその人らしさ（ふつうの競り）もこの値以上のときだけ。省く＝見ない")
    ap.add_argument("--hnf-iou", type=float, default=0.3); ap.add_argument("--hnf-rounds", type=int, default=2)
    a = ap.parse_args()
    rg_new = []  # --reappear-gate（見え直しの飛び）
    w = Work(a.work)
    if a.cands == "auto": a.cands = "人_低め_0.02.npz" if w.path("人_低め_0.02.npz").exists() else "人.npz"
    OUT = w.path(a.out_dir) if a.out_dir else w.dir; OUT.mkdir(parents=True, exist_ok=True)
    MID = OUT / "追跡の途中"; MID.mkdir(exist_ok=True)
    w.progress(JOB, 0, "人.npz と見本を読んでいる")
    T0 = time.time()
    with w.timer(STAGE, 装置="GPU" if a.samurai != "none" else "CPU", 名前="全体", samurai=a.samurai) as tm_all:
        # ---- その人らしさ
        with w.timer(STAGE, 装置="CPU", 名前="全員", 段="1 その人らしさ（見分けAI＋髪）") as tm:
            Z = np.load(w.path(a.cands)); T, BOX, NN = Z["t"], Z["box"].astype(np.float64), Z["n"]
            FE = Z["feat"].astype(np.float32); HR = Z["hair"].astype(np.float32)
            K, P = BOX.shape[:2]; H = P
            ok = (~np.isnan(BOX).any(axis=2)) & np.isfinite(FE).all(-1) & (np.abs(np.nan_to_num(FE)).sum(-1) > 0)
            ok &= np.arange(P)[None] < NN[:, None]
            FE = np.nan_to_num(FE); X = np.sqrt(np.clip(np.nan_to_num(HR), 0, None))
            jmap = cand_map(w, a.cands, Z)  # 見本・確定.json・登録の (k, j) は 人.npz の番号。候補のファイルが違えば時刻と枠で取り直す
            weak = np.zeros((K, P), bool); weak_why = {}; n_extend = 0; n_back = 0
            if a.weak and "kp_same_hi" in Z.files:
                weak, weak_why = weak_marks(Z, ok, T, a.weak_thr, a.weak_dup, a.weak_np_det, a.weak_np_cover,
                                            a.weak_static, a.weak_static_iou, a.weak_static_frac)
                for v in weak_why.values(): ok &= ~v
                if a.weak_full:
                    fb = Z["full_box"].astype(np.float64); use = weak & np.isfinite(fb).all(-1)
                    BOX[use] = fb[use]
                if a.weak_extend > 0:  # 頭だけの枠でも体の点が「足」まで出て、全身と見なされていることがある（0:06 のmember_j）
                    ext = weak & ~((Z["full_how"] == 1) if "full_how" in Z.files and a.weak_extend_own else False)
                    n_ext = extend_short(BOX, ext, ok & ~weak, a.weak_extend); n_extend = n_ext
                if a.weak_behind:
                    n_back = behind_front(BOX, weak, ok & ~weak)
                if a.weak_max_iou > 0:  # 2026-12-09 γ（既定 0＝切）: 確かな候補と大きく重なる弱い候補は、その人の枠と区別できないので使わない（1:05.40 のmember_m）
                    st_ = ok & ~weak; n_wmi = 0; m_wmi = np.zeros((K, P), bool)
                    for k_ in np.where((weak & ok).any(1))[0]:
                        js_ = np.where(weak[k_] & ok[k_])[0]; ss_ = np.where(st_[k_])[0]
                        if not len(ss_): continue
                        hit_ = iou_mat(BOX[k_, js_], BOX[k_, ss_]).max(1) >= a.weak_max_iou
                        ok[k_, js_[hit_]] = False; weak[k_, js_[hit_]] = False; m_wmi[k_, js_[hit_]] = True; n_wmi += int(hit_.sum())
                    weak_why["確かな候補と重なる"] = m_wmi; print("確かな候補と重なる弱い候補を使わない:", n_wmi, flush=True)
            elif "kp_same_hi" in Z.files:  # --no-weak: 弱い候補は選ばない
                ok &= ~(np.nan_to_num(Z["det"][..., 4], nan=-1.0) < a.weak_thr)
            SJ = json.load(open(w.path(a.samples)))["見本"]
            SJ = {n: [dict(s, k=kk, j=jj) for s in v if (kj := jmap(s["k"], s["j"])) for kk, jj in [kj]] for n, v in SJ.items()}
            names = load_names(w, a, SJ)
            miss = [n for n in names if not SJ.get(n)]
            if miss: print("見本が無いので追えない:", miss)
            names = [n for n in names if SJ.get(n)]
            GF = [np.array([FE[s["k"], s["j"]] for s in SJ[n] if ok[s["k"], s["j"]]], np.float32).reshape(-1, FE.shape[-1]) for n in names]
            GH = [[X[s["k"], s["j"]] for s in SJ[n] if X[s["k"], s["j"]].sum() > 0] for n in names]
            S = similarity(FE, X, ok, GF, GH, a.hair)
            Cs = {n: margin(S, ok, p) for p, n in enumerate(names)}
            Craw = dict(Cs)  # ふつうの競り（弱い候補の点数に置き換える前。--glimpse で使う）
            tm.update({"コマ数": int(K), "人数": len(names), "見本": {n: len(g) for n, g in zip(names, GF)}})
        # ---- 確定.json と、決め直す人
        CF = json.load(open(w.path("確定.json"))) if w.path("確定.json").exists() else {}
        for key in ("確定", "違う"):  # 確定.json の j も 人.npz の番号
            es = []
            for e in CF.get(key, []):
                if "j" in e:
                    k_ = int(np.argmin(np.abs(T - e["t"]))); kj = jmap(k_, int(e["j"]))
                    if kj is None: continue
                    e = dict(e, j=kj[1])
                es.append(e)
            if key in CF: CF[key] = es

        def kof(t_):
            k = int(np.argmin(np.abs(T - t_)))
            return k if abs(T[k] - t_) <= 0.05 else None
        allow0 = {n: np.ones((K, P + 1), bool) for n in names}; forced = {n: {} for n in names}
        for e in CF.get("確定", []):
            k = kof(e["t"])
            if k is None or e["名前"] not in allow0: continue
            n, j = e["名前"], int(e["j"]) if "j" in e else None
            if j is None: continue
            allow0[n][k] = False; allow0[n][k, j] = True; forced[n][k] = j
            for m in names:
                if m != n: allow0[m][k, j] = False  # ほかの人の「確定」の候補は選べない
        for e in CF.get("違う", []):
            k = kof(e["t"])
            if k is not None and e["名前"] in allow0 and "j" in e: allow0[e["名前"]][k, int(e["j"])] = False
        if a.reappear_forbid and os.path.exists(a.reappear_forbid):  # --reappear-gate の前の回で見つけた、飛んだ見え直し
            for e in json.load(open(a.reappear_forbid))["選べない"]:
                if e["名前"] in allow0: allow0[e["名前"]][int(e["k"]), int(e["j"])] = False
        for e in CF.get("隠れている", []):
            k = kof(e["t"])
            if k is not None and e["名前"] in allow0: allow0[e["名前"]][k] = False; allow0[e["名前"]][k, H] = True; forced[e["名前"]][k] = H
        # 段階5.5 の人手による遡り訂正。通常の確定アンカーを優先し、訂正アンカーは候補番号を
        # 人.npz の現在の候補配列へ変換してから全時間経路の制約に加える。
        retro_by_name = {n: {} for n in names}; retro_errors = []; reappear_anchor_applied = False
        manual_forced = {n: dict(v) for n, v in forced.items()}
        for corr in CF.get("遡り訂正", []):
            n = corr.get("名前"); state_ = corr.get("状態")
            if n not in allow0 or state_ not in ("隠れている", "見失い", "画面の外"):
                retro_errors.append(f"訂正の名前/状態が不正: {n!r}/{state_!r}"); continue
            t0, t1 = float(corr["t0"]), float(corr["t1"])
            if t1 < t0: t0, t1 = t1, t0
            frames = np.where((T >= t0 - 1e-6) & (T <= t1 + 1e-6))[0].tolist()
            if not frames:
                # 秒区間の端がフレーム間にある場合は最近傍フレームを含める。
                frames = sorted(set(k for t_ in (t0, t1) if (k := kof(t_)) is not None))
            anchor = corr.get("再出現")
            anchor_k = kof(float(anchor["t"])) if anchor else None
            anchor_j = None
            if anchor:
                if anchor_k is None:
                    retro_errors.append(f"{n}: 再出現 {anchor.get('t')}s に対応するフレームなし")
                else:
                    mapped = jmap(anchor_k, int(anchor["j"]))
                    if mapped is None: retro_errors.append(f"{n} {T[anchor_k]:.3f}s: 再出現候補 j={anchor.get('j')} を変換できない")
                    else: anchor_j = int(mapped[1])
            for k in frames:
                if k == anchor_k and anchor_j is not None: continue  # 再出現アンカーは区間終端の状態より優先
                if k in manual_forced[n]:
                    retro_errors.append(f"{n} {T[k]:.3f}s: 手動アンカー優先（訂正状態 {state_} は適用せず）")
                    continue
                retro_by_name[n][k] = state_
                allow0[n][k] = False; allow0[n][k, H] = True; forced[n][k] = H
            if anchor and anchor_j is not None:
                k = anchor_k; j = anchor_j
                if k in manual_forced[n] and manual_forced[n][k] != j:
                    retro_errors.append(f"{n} {T[k]:.3f}s: 手動アンカー j={manual_forced[n][k]} 優先、訂正 j={j} は衝突")
                elif not ok[k, j]:
                    retro_errors.append(f"{n} {T[k]:.3f}s: 再出現候補 j={j} は使用不可");
                elif not allow0[n][k, j]:
                    retro_errors.append(f"{n} {T[k]:.3f}s: 再出現候補 j={j} は既存の確定/違う制約と衝突")
                elif any(forced[m].get(k) == j for m in names if m != n):
                    retro_errors.append(f"{n} {T[k]:.3f}s: 再出現候補 j={j} は別人の手動アンカーと衝突")
                else:
                    allow0[n][k] = False; allow0[n][k, j] = True; forced[n][k] = j
                    for m in names:
                        if m != n: allow0[m][k, j] = False
                    reappear_anchor_applied = True
                    print(f"遡り訂正アンカー: {n} {T[k]:.3f}s j={j}（全時間経路を再計算）", flush=True)
        if retro_errors:
            for msg in retro_errors: print("遡り訂正を適用できない/競合:", msg, flush=True)
        REG = {n: [kj for c in v if (kj := jmap(*c))] for n, v in registry_cands(w).items()}
        if a.names_file and not a.names:  # 5.5 の --apply が書いた 決め直す.json（2026-12-05 通し試しで、画面から決め直す入口が無かったので足した）
            fn = w.path(a.names_file)
            if not fn.exists(): raise FileNotFoundError(f"{a.names_file} がありません（先に 5.5 の確かめる画面で反映する）")
            a.names = ",".join(json.load(open(fn)).get("名前") or [])
            if not a.names: raise ValueError(f"{a.names_file} に決め直す人がいません")
        redo = list(names) if reappear_anchor_applied else (a.names.split(",") if a.names else list(names))
        redo.extend(n for n in names if retro_by_name[n] and n not in redo)
        paths, starts = {}, {}
        for n in names:  # 決め直さない人は、今の結果を読む（無ければ決め直す）
            if n in redo: continue
            p_ = OUT / f"{n}_追跡.json"
            if p_.exists() and "j" in (d_ := json.load(open(p_))) and len(d_["j"]) == K:
                paths[n] = [H if j < 0 else j for j in d_["j"]]
            else:
                print(n, "は今の結果が無いので決め直す"); redo.append(n)
        bans = {n: allow0[n].copy() for n in names}

        def start_of(n):
            C = Cs[n]; al = bans[n]
            fz = [(k, j) for k, j in forced[n].items() if j < P]
            cand = fz or REG.get(n) or [(s["k"], s["j"]) for s in SJ[n]]
            cand = [(k, j) for k, j in cand if ok[k, j] and al[k, j]]
            src = "確定" if fz else ("登録の仲間" if REG.get(n) else "見本")
            if not cand:
                v = np.where(ok & al[:, :P], C, -np.inf); k, j = np.unravel_index(int(np.argmax(v)), v.shape); src = "全体"
                cand = [(int(k), int(j))]
            k, j = max(cand, key=lambda c: C[c[0], c[1]])
            return int(k), int(j), src

        def run(n):
            k0, n0, src = start_of(n); starts[n] = {"t": round(float(T[k0]), 3), "k": k0, "j": n0, "元": src, "競り": round(float(Cs[n][k0, n0]), 3)}
            ks, pth = decide(Cs[n], BOX, ok, k0, n0, a.switch, a.hide_cost, bans[n], WK, a.weak_switch)
            paths[n] = pth
        # ---- 弱い候補の点数（2026-12-06 採用の記録 25）: 1回目は弱い候補なしで全員を決め、そのコマで「確か」に見えている人を、
        #      弱い候補の競りの相手から除く（頭だけの枠は、前に立つ見えている人に似て見えるため）
        WK = None; weak_log = {}
        if weak.any():
            with w.timer(STAGE, 装置="CPU", 名前="全員", 段="2a 弱い候補の点数（弱い候補なしの1回目）") as tm:
                EX = np.zeros((K, len(names)), bool); keep_b = bans
                bans = {n: allow0[n].copy() for n in names}
                for n in names: bans[n][:, :P] &= ~weak
                for p_, n in enumerate(names):
                    k0, n0, _ = start_of(n)
                    ks1, p1 = decide(Cs[n], BOX, ok, k0, n0, a.switch, a.hide_cost, bans[n])
                    s1 = sure_of(Cs[n], BOX, ks1, p1, P, a.sure, "iou")
                    EX[:, p_] = np.array(s1) & (np.array(p1) < P)
                bans = keep_b
                det_ = np.nan_to_num(Z["det"][..., 4], nan=-1.0)
                for p_, n in enumerate(names):
                    E = weak_score(S, p_, EX, det_, a.weak_thr, a.hide_cost, a.weak_gain, a.weak_cap, a.weak_log)
                    Cs[n] = np.where(weak, E, Cs[n]).astype(np.float32)
                WK = weak
                weak_log = {"弱い候補": int(weak.sum()), **{f"使わない（{k_}）": int(v.sum()) for k_, v in weak_why.items()}, "背を伸ばした": n_extend, "前の人より奥にした": n_back,
                            "確かな人（1回目）の平均": round(float(EX.sum(1).mean()), 2)}
                tm.update(weak_log)
            print("弱い候補:", weak_log, "見本などの写し:", getattr(jmap, "stat", "そのまま"), flush=True)
        # ---- A6 試し: 13人の同時割り当て（ラグランジュ緩和 / 消去法＋ラグランジュ緩和）
        Cs_orig = {n: Cs[n].copy() for n in names}
        if a.joint != "none" and len(redo) == len(names):
            with w.timer(STAGE, 装置="CPU", 名前="全員", 段=f"2b 同時割り当て（{a.joint}）") as tm_j:
                Cs_j = {n: Cs[n].copy() for n in names}
                if a.joint == "elim":
                    # 1回目（現在の独立ビタビ、弱い候補なし）で各コマに「確か」に見えている人の (k, j) を求め、
                    # 別の候補 j' でその人を競りの相手から除いた競りを計算する（ただし sure 判定は元の Cs_orig を使う）
                    EX_j = np.zeros((K, len(names)), bool); EX_cand = np.full((K, len(names)), -1, int)
                    for p_, n in enumerate(names):
                        k0_, n0_, _ = start_of(n)
                        al_ = allow0[n].copy()
                        if WK is not None: al_[:, :P] &= ~WK
                        ks1, p1 = decide(Cs_orig[n], BOX, ok, k0_, n0_, a.switch, a.hide_cost, al_)
                        s1 = sure_of(Cs_orig[n], BOX, ks1, p1, P, a.sure, "iou")
                        for k_ in range(K):
                            if s1[k_] and p1[k_] < P: EX_j[k_, p_] = True; EX_cand[k_, p_] = p1[k_]
                    for p_, n in enumerate(names):
                        # コマ k・候補 j で、別の候補で確かな相手 q (EX_j[k, q] かつ EX_cand[k, q] != j) を競り相手から外す
                        Sx = S.copy()
                        for q_ in range(len(names)):
                            if q_ == p_: continue
                            mask_q = EX_j[:, q_][:, None] & (EX_cand[:, q_][:, None] != np.arange(P)[None])
                            Sx[:, :, q_] = np.where(mask_q, -np.inf, Sx[:, :, q_])
                        other_max = np.delete(Sx, p_, axis=-1).max(-1)
                        Ce = np.where(ok & np.isfinite(other_max), S[..., p_] - other_max, Cs_orig[n])
                        # 強い候補のみ消去法を適用（最大 +0.15 の押し上げに抑え、誤検出への過剰反応を防ぐ）
                        strong_m = ok & (~weak if WK is not None else True)
                        boost = np.clip(Ce - Cs_orig[n], 0.0, 0.15)
                        Cs_j[n] = np.where(strong_m, Cs_orig[n] + 0.5 * boost, Cs_orig[n]).astype(np.float32)
                lam = np.zeros((K, P), np.float32)
                best_state = None  # (衝突コマ数, -真の合計スコア, pathsコピー, 反復回)
                start_info = {n: start_of(n) for n in names}
                for n in names:
                    k0_, n0_, src_ = start_info[n]
                    starts[n] = {"t": round(float(T[k0_]), 3), "k": k0_, "j": n0_, "元": src_, "競り": round(float(Cs_orig[n][k0_, n0_]), 3)}
                for it in range(a.joint_iters):
                    cur_paths = {}; cnt = np.zeros((K, P), int); tot = 0.0
                    for n in names:
                        k0_, n0_, _ = start_info[n]
                        C_eff = (Cs_j[n] - lam).astype(np.float32)
                        _, pth_ = decide(C_eff, BOX, ok, k0_, n0_, a.switch, a.hide_cost, bans[n], WK, a.weak_switch)
                        cur_paths[n] = pth_
                        for k_, m_ in enumerate(pth_):
                            if m_ < P: cnt[k_, m_] += 1; tot += float(Cs_j[n][k_, m_])
                            else: tot -= a.hide_cost
                    n_coll = int(np.maximum(0, cnt - 1).sum())
                    key = (n_coll, -tot)
                    if best_state is None or key < best_state[0]:
                        best_state = (key, {n: list(v) for n, v in cur_paths.items()}, it + 1, n_coll, round(tot, 2))
                    if n_coll == 0:
                        break
                    step = a.joint_step / (1.0 + 0.15 * it)
                    lam = np.maximum(0.0, lam + step * (cnt - 1).astype(np.float32))
                paths = best_state[1]
                print(f"同時割り当て({a.joint}): 反復 {best_state[2]}/{a.joint_iters} で最良 衝突={best_state[3]}コマ 合計点数={best_state[4]}", flush=True)
                tm_j.update({"反復": best_state[2], "残り衝突": best_state[3], "合計点数": best_state[4]})
        else:
            for i, n in enumerate(redo):
                with w.timer(STAGE, 装置="CPU", 名前=n, 段="2 道筋（ビタビ）") as tm:
                    run(n); tm["追い始め"] = starts[n]
                w.progress(JOB, 5 + 30 * (i + 1) / len(redo), f"{n} の道筋を決めた（{i + 1}/{len(redo)}）")
        # ---- ぶつかりの直し（2026-12-05 S15 の調べで決めた形）
        #   数えるのは、2人とも見えていて同じ候補（同じ (k, j)）を指すコマ。2人の続く区間ごとに、
        #   ・直前（区間の1コマ前）に「隠れている／画面の外」だった方（後から入ってきた方）が譲る（目で確かめて 67% が正しく直った）
        #   ・どちらも直前に見えていた（または両方隠れていた）ときは、その区間を禁じたときの点数の下がりが小さい方が譲る（53%）
        #   譲る方は、その区間のその候補だけを選べなくして決め直す。競りの低い方を譲らせる形は 29% で逆効果だった。
        #   直らなかったコマは、2人とも「確か」を外す（使用者の優先順位: 誤りを確かと言うのが最悪）
        fix_log = {"説明": "2人とも見えていて同じ候補 (k, j) を指すコマ（人の組×コマ）。後から入ってきた方（直前に隠れている・画面の外）が、"
                         "どちらも直前に見えていたときは点数の下がりが小さい方が、その区間だけその候補を選べなくして決め直した。直らなかったコマは2人とも確かを外した",
                   "回ごと": [], "直した": [], "直らなかった": []}
        score_of = {}
        with w.timer(STAGE, 装置="CPU", 名前="全員", 段="3 ぶつかりの直し") as tm:
            for n in redo:  # 今の点数
                k0, n0 = starts[n]["k"], starts[n]["j"]; decide(Cs[n], BOX, ok, k0, n0, a.switch, a.hide_cost, bans[n], WK, a.weak_switch); score_of[n] = decide.last_score
            iou0 = len(collisions(paths, names, BOX, P, a.fix_iou)); fix_log["重なり0.5以上で数えた数（直す前）"] = iou0
            hits0 = same_hits(paths, names, P); fix_log["直す前"] = len(hits0)
            hits = hits0; first = {(k, x, y): m for k, m, x, y in hits0}

            def drop(n, km):
                """その区間のその候補を禁じたときの点数の下がり"""
                al = bans[n].copy()
                for k, m in km: al[k, m] = False
                k0, n0 = starts[n]["k"], starts[n]["j"]
                if not al[k0, n0]: return 1e9
                decide(Cs[n], BOX, ok, k0, n0, a.switch, a.hide_cost, al, WK, a.weak_switch)
                return score_of[n] - decide.last_score
            for r in range(a.fix_rounds if a.fix else 0):
                if not hits: break
                ch = set(); why = {"後から入った方": 0, "点数の下がりが小さい方": 0, "相手は決め直さない人": 0, "直せない": 0}
                for g in group_hits(hits):
                    x, y = g["p"]; kb = g["k0"] - 1
                    can = lambda n: n in redo and not any(k in forced[n] for k, _ in g["km"])  # noqa: E731
                    hx, hy = (kb >= 0 and paths[x][kb] == H), (kb >= 0 and paths[y][kb] == H)
                    cand = [n for n in (x, y) if can(n)]
                    if not cand: why["直せない"] += 1; continue
                    if hx != hy and (x if hx else y) in cand: give = x if hx else y; why["後から入った方"] += 1
                    elif len(cand) == 1: give = cand[0]; why["相手は決め直さない人"] += 1
                    else: give = min(cand, key=lambda n: drop(n, g["km"])); why["点数の下がりが小さい方"] += 1
                    for k, m in g["km"]: bans[give][k, m] = False
                    ch.add(give)
                for n in ch:
                    with w.timer(STAGE, 装置="CPU", 名前=n, 段=f"3 ぶつかりの直し {r + 1}回目の決め直し"):
                        run(n); score_of[n] = decide.last_score
                hits = same_hits(paths, names, P)
                fix_log["回ごと"].append({"回": r + 1, "決め直した人": sorted(ch), "譲った理由（区間の数）": why, "残り": len(hits)})
                print(f"ぶつかりの直し {r + 1}回目: 決め直し {len(ch)}人 {why} → 残り {len(hits)}コマ", flush=True)
                if not ch: break
            last = {(k, x, y) for k, m, x, y in hits}
            fix_log["直した"] = [{"t": round(float(T[k]), 3), "2人": [x, y], "j": int(m)} for (k, x, y), m in first.items() if (k, x, y) not in last]
            fix_log["直らなかった"] = [{"t": round(float(T[k]), 3), "2人": [x, y], "j": int(m)} for k, m, x, y in hits]
            fix_log["重なり0.5以上で数えた数（直した後）"] = len(collisions(paths, names, BOX, P, a.fix_iou))
            unsure = {}
            for k, m, x, y in hits: unsure.setdefault(x, set()).add(k); unsure.setdefault(y, set()).add(k)
            tm.update({"直す前": len(hits0), "直した後": len(hits), "重なり0.5以上": [iou0, fix_log["重なり0.5以上で数えた数（直した後）"]]})
        w.progress(JOB, 40, f"ぶつかり {len(hits0)} → {len(hits)}コマ")
        # ---- 確かな所にいるのに隠れている（夜間 2026-12-06 Task 3、意見 B）
        hnf_log = None
        if a.hide_near_free > 0:
            with w.timer(STAGE, 装置="CPU", 名前="全員", 段="3a 確かな所の隠れている") as tm:
                det_b = np.nan_to_num(Z["det"][..., 4], nan=-1.0)
                khi_b = np.nan_to_num(Z["kp_same_hi"]) if "kp_same_hi" in Z.files else np.zeros((K, P))
                hnf_log = {"説明": "隠れているコマで、予測の位置に名前の無い確かな候補が重なる所は、隠れているの損を足して決め直した", "回ごと": []}
                for r in range(a.hnf_rounds):
                    fr_b = free_strong(paths, names, BOX, ok, det_b, khi_b, P, a.free_det, a.free_dup)
                    ch = {}
                    for n in redo:
                        pn = paths[n]; bx = [BOX[k, m].tolist() if m < P else None for k, m in enumerate(pn)]
                        pred = fill_hidden(bx, [None] * K)
                        hc = np.full(K, a.hide_cost, np.float32); nb = 0
                        for k in range(K):
                            if pn[k] != H or pred[k] is None or not fr_b[k].any(): continue
                            js = np.where(fr_b[k])[0]
                            ov = iou_mat(np.array([pred[k]]), BOX[k, js])[0]; js = js[ov >= a.hnf_iou]
                            if a.hnf_c is not None: js = js[Craw[n][k, js] >= a.hnf_c]  # 見た目もその人らしい候補だけ
                            if len(js): hc[k] += a.hide_near_free; nb += 1
                        if not nb: continue
                        al = bans[n].copy()
                        for m in names:
                            if m == n: continue
                            for k, j in enumerate(paths[m]):
                                if j < P: al[k, j] = False
                        k0, n0 = starts[n]["k"], starts[n]["j"]
                        if not al[k0, n0]: continue
                        _, p2 = decide(Cs[n], BOX, ok, k0, n0, a.switch, hc, al, WK, a.weak_switch)
                        d_ = sum(1 for x, y in zip(pn, p2) if x != y)
                        if d_: paths[n] = p2; ch[n] = {"隠れの損を足したコマ": nb, "変わったコマ": d_, "隠れているから見えているへ": sum(1 for x, y in zip(pn, p2) if x == H and y < P)}
                    hnf_log["回ごと"].append(ch)
                    print(f"確かな所の隠れている {r + 1}回目:", {n: v["隠れているから見えているへ"] for n, v in ch.items()}, flush=True)
                    if not ch: break
                tm.update({"回": len(hnf_log["回ごと"])})
                json.dump(hnf_log, open(OUT / "確かな所の隠れている.json", "w"), ensure_ascii=False)
        # ---- 名前の無い人の枠（夜間 2026-12-06 Task 2、意見 A）
        free_got = {n: set() for n in names}; free_log = None

        def wk_of(n, pth_):
            """確かの「続いている」に使わない候補: 弱い候補と、名前の無い枠から当て直したコマ（確かめていないので。弱い候補と同じ扱い）"""
            if not free_got.get(n): return WK
            m_ = WK.copy() if WK is not None else np.zeros((K, P), bool)
            for k in free_got[n]:
                if pth_[k] < P: m_[k, pth_[k]] = True
            return m_
        if a.free_names:
            with w.timer(STAGE, 装置="CPU", 名前="全員", 段="3b 名前の無い人の枠") as tm:
                det_f = np.nan_to_num(Z["det"][..., 4], nan=-1.0)
                khi_f = np.nan_to_num(Z["kp_same_hi"]) if "kp_same_hi" in Z.files else np.zeros((K, P))
                if a.free_upgrade > 0:
                    # 2026-12-07 使用者の答え Q2（0:36.15 member_iの枠が上半身だけで小さい）: 本人が選んだ弱い候補（確からしさ < --free-det）が、
                    # だれも選ばない確かな候補の中にほぼ入る（本人の枠の --free-upgrade 以上）なら、確かな方に乗り換える（同じ人を小さく捉えた弱い候補）
                    fr_u = free_strong(paths, names, BOX, ok, det_f, khi_f, P, a.free_det, a.free_dup, vis_iou=2.0)
                    n_up = 0; n_hid = 0; upg = set()
                    for k in range(K):
                        cand = np.where(fr_u[k])[0]
                        if not len(cand): continue
                        for n in names:
                            j0 = paths[n][k]
                            if j0 >= P or det_f[k, j0] >= a.free_det: continue
                            b0 = BOX[k, j0]; a0 = max(1e-6, (b0[2] - b0[0]) * (b0[3] - b0[1]))
                            if a.free_upgrade_hidden == "skip":
                                hid = False
                                for m in names:
                                    jm = paths[m][k]
                                    if m == n or jm >= P or jm == j0: continue
                                    bm = BOX[k, jm]
                                    im = max(0, min(b0[2], bm[2]) - max(b0[0], bm[0])) * max(0, min(b0[3], bm[3]) - max(b0[1], bm[1]))
                                    if im / a0 >= 0.5: hid = True; break
                                if hid: n_hid += 1; continue
                            best = None
                            for j in cand:
                                if any(paths[m][k] == j for m in names): continue
                                bj = BOX[k, j]
                                inter = max(0, min(b0[2], bj[2]) - max(b0[0], bj[0])) * max(0, min(b0[3], bj[3]) - max(b0[1], bj[1]))
                                if inter / a0 >= a.free_upgrade and (bj[3] - bj[1]) > (b0[3] - b0[1]) and (best is None or det_f[k, j] > det_f[k, best]): best = j
                            if best is not None: paths[n][k] = int(best); n_up += 1; upg.add((n, k))
                    n_fill = 0
                    if a.free_upgrade_fill:
                        # 夜間 2026-12-08（記録 57）: 乗り換えたコマの隣で、本人の候補が弱くない（確からしさ ≥ --free-det）ため乗り換えなかったコマも、
                        # 同じ確かな候補のつながり（隣の乗り換え先と重なり 0.5 以上）が本人の枠を --free-upgrade 以上含むなら乗り換える（足元の跳ねを無くす）
                        grow = True
                        while grow:
                            grow = False
                            for n, k in sorted(upg):
                                for k2 in (k - 1, k + 1):
                                    if not (0 <= k2 < K) or (n, k2) in upg: continue
                                    j0 = paths[n][k2]
                                    if j0 >= P: continue
                                    b0 = BOX[k2, j0]; a0 = max(1e-6, (b0[2] - b0[0]) * (b0[3] - b0[1]))
                                    if a.free_upgrade_hidden == "skip" and any(
                                            paths[m][k2] < P and paths[m][k2] != j0 and m != n and
                                            max(0, min(b0[2], BOX[k2, paths[m][k2]][2]) - max(b0[0], BOX[k2, paths[m][k2]][0])) *
                                            max(0, min(b0[3], BOX[k2, paths[m][k2]][3]) - max(b0[1], BOX[k2, paths[m][k2]][1])) / a0 >= 0.5
                                            for m in names): continue
                                    best = None
                                    for j in np.where(fr_u[k2])[0]:
                                        if any(paths[m][k2] == j for m in names): continue
                                        bj = BOX[k2, j]
                                        inter = max(0, min(b0[2], bj[2]) - max(b0[0], bj[0])) * max(0, min(b0[3], bj[3]) - max(b0[1], bj[1]))
                                        if inter / a0 < a.free_upgrade or (bj[3] - bj[1]) <= (b0[3] - b0[1]): continue
                                        if iou_mat(np.array([bj]), np.array([BOX[k, paths[n][k]]]))[0, 0] < 0.5: continue
                                        if best is None or det_f[k2, j] > det_f[k2, best]: best = j
                                    if best is not None: paths[n][k2] = int(best); upg.add((n, k2)); n_fill += 1; grow = True
                    tm.update({"弱い候補から確かな候補へ乗り換え": n_up, "隠れているので乗り換えない": n_hid, "つながりで埋めた": n_fill})
                    print("弱い候補から確かな候補へ乗り換え:", n_up, "隠れているので乗り換えない:", n_hid, "つながりで埋めた:", n_fill, flush=True)
                fr0 = free_strong(paths, names, BOX, ok, det_f, khi_f, P, a.free_det, a.free_dup)
                trs = free_tracks(fr0, BOX)
                Cf = Cs
                if a.free_ex in ("sure", "hidden", "gate"):  # そのコマで（gate は --free-floor のために「見えていない全員の中」の競りも作る）別の所に見えている人は、この候補ではないので競りの相手から除く
                    EXf = np.zeros((K, len(names)), bool)
                    for p_, n in enumerate(names):
                        if a.free_ex in ("hidden", "gate"): EXf[:, p_] = np.array(paths[n]) < P; continue
                        su_ = sure_of(Cs[n], BOX, list(range(K)), paths[n], P, a.sure, "iou", WK)
                        for k in unsure.get(n, ()): su_[k] = False
                        EXf[:, p_] = np.array(su_) & (np.array(paths[n]) < P)
                    Cf = {n: weak_score(S, p_, EXf, np.full((K, P), a.weak_thr), a.weak_thr, 0.0, 1.0, a.free_cap, 0.0) for p_, n in enumerate(names)}
                gate = a.free_ex == "gate"
                got, used_t, alog = free_assign(paths, redo, Cf, BOX, T, trs, P, a.free_len, a.free_c, a.free_speed,
                                                S if gate else None, {n: p_ for p_, n in enumerate(names)}, a.free_cap, a.free_floor)
                free_got.update(got)
                rest = []
                for ti, tr in enumerate(trs):
                    if ti in used_t: continue
                    nh = [sum(1 for n in names if paths[n][k] == H) for k, _ in tr]
                    why = "全員見えている（二重など）" if max(nh) == 0 else ("短い" if len(tr) < a.free_len else "合う人がいない（競り・動ける範囲）")
                    rest.append({"t": [round(float(T[k]), 3) for k, _ in tr], "box": [[round(float(v), 1) for v in BOX[k, j]] for k, j in tr],
                                 "det": [round(float(det_f[k, j]), 2) for k, j in tr], "理由": why, "人ごと": free_assign.diag.get(ti, {})})
                n_rest = {}
                for r_ in rest: n_rest[r_["理由"]] = n_rest.get(r_["理由"], 0) + len(r_["t"])
                free_log = {"説明": "名前の無い確かな候補（確からしさ ≥ %g・二重でない・だれも選ばず・見えている枠と 0.5 未満）のつながりを、"
                                    "その間ずっと隠れている・画面の外の人に、競りと動ける範囲で当て直した。当てたコマは確かにしない" % a.free_det,
                            "候補×コマ（当て直す前）": int(fr0.sum()), "つながり": len(trs), "当てたつながり": len(used_t),
                            "当てたコマ": sum(len(v) for v in free_got.values()), "残りのコマ（理由ごと）": n_rest, **free_assign.stat,
                            "当てた": alog, "名前の無い枠": rest}
                json.dump(free_log, open(OUT / "名前の無い枠.json", "w"), ensure_ascii=False)
                tm.update({k_: v for k_, v in free_log.items() if k_ not in ("当てた", "名前の無い枠", "説明")})
            print("名前の無い人の枠:", {k_: v for k_, v in free_log.items() if k_ not in ("当てた", "名前の無い枠", "説明")}, flush=True)
        # ---- 仕上げ（画面の外・隠れている間の枠・SAMURAI・確か）と書き出し
        VW = int(w.settings.get("幅") or 1920); VH = int(w.settings.get("高さ") or 1080)
        v_bot = int(w.settings.get("映像の下の行") or VH)
        if a.dump: np.savez_compressed(MID / "_候補_調べ.npz", BOX=BOX, ok=ok, weak=weak, T=T)
        summary = {}; G = P + 1  # 道筋の状態 G = 一瞬見えた（--glimpse）
        det_all = np.nan_to_num(Z["det"][..., 4], nan=-1.0)
        g_use = ok & (det_all >= a.glimpse_det) & ((~weak) | (weak if a.glimpse_weak else False))
        taken = {}  # 名前 → コマ → 「見えている・確か」の枠（--glimpse-taken。この回の全員の結果）
        if a.glimpse and (a.glimpse_taken or a.glimpse_ex):
            for n in names:
                su_ = sure_of(Cs[n], BOX, list(range(K)), paths[n], P, a.sure, "iou", wk_of(n, paths[n]))
                for k in unsure.get(n, ()): su_[k] = False
                for k in free_got.get(n, ()): su_[k] = False
                taken[n] = {k: BOX[k, m] for k, m in enumerate(paths[n]) if m < P and su_[k]}
        rg_new = []  # --reappear-gate
        for i, n in enumerate(redo):
            pth = list(paths[n]); ks = list(range(K)); Tk = [float(T[k]) for k in ks]
            glb = {}; Cg = Craw[n]
            if a.glimpse:
                def free(b, k, n=n):
                    for m_, tk in taken.items():
                        if m_ != n and k in tk and iou(b, tk[k]) >= 0.5: return False
                    return True
                Cg = Craw[n]
                if a.glimpse_ex:  # そのコマでほかの所に確かに見えている人は、この候補ではないので競りの相手から除く
                    EXg = np.zeros((K, len(names)), bool)
                    for p_, m_ in enumerate(names):
                        if m_ != n:
                            for k in taken[m_]: EXg[k, p_] = True
                    Cg = weak_score(S, names.index(n), EXg, np.full((K, P), a.weak_thr), a.weak_thr, 0.0, 1.0, 1.0, 0.0)
                    Cg = np.where(ok, np.maximum(Cg, Craw[n]), -9)
                glb = glimpse(pth, ks, T, BOX, ok, Cg, H, G, free if a.glimpse_taken else None, a.glimpse_c, a.glimpse_run, a.glimpse_speed, a.glimpse_short, g_use,
                              (Z["parts"][..., -1].astype(bool) if a.glimpse_feet_keep and "parts" in Z.files else None))
            boxes = [BOX[k, m].tolist() if m < P else glb.get(q) for q, (k, m) in enumerate(zip(ks, pth))]
            outside = outside_of(boxes, Tk, VW, v_bot, entering=True, exit_out=a.exit_out) if a.outside else [None] * K
            for q, k in enumerate(ks):
                if (NN[k] == 0 or not ok[k].any()) and pth[q] == H: outside[q] = "映っていない"  # 使える候補が無い（弱い候補を除いたあと）も
            sure = sure_of(Cs[n], BOX, ks, pth, P, a.sure, "iou", wk_of(n, pth))
            for k in unsure.get(n, ()): sure[k] = False  # 直らなかったぶつかり: 2人とも確かを外す
            if a.sudden_out:  # 夜間 2026-12-06 Task 4（意見 C）: 確かに見えていた人が、覆う人がいないのに急に見えなくなったら「画面の外」
                q = 0
                while q < K:
                    if boxes[q] is not None or outside[q]: q += 1; continue
                    e = q
                    while e < K and boxes[e] is None and not outside[e]: e += 1
                    if q > 0 and boxes[q - 1] is not None and any(sure[max(0, q - 6):q]) and Tk[min(e, K - 1)] - Tk[q] >= a.sudden_min:
                        b = boxes[q - 1]; oth = [BOX[q, paths[m][q]] for m in names if m != n and paths[m][q] < P]
                        cv = max((cover(b, c) for c in oth), default=0.0)
                        if cv < a.sudden_cover:
                            for x in range(q, e): outside[x] = "急に消えた"
                    q = e
            # 5.5 の判断が自動判定に優先する。「見失い」は外でも隠れでも断定せず、
            # 自動 outside/sudden-out をこの区間だけ抑止する。
            retro_states = retro_by_name.get(n, {})
            for k, rs in retro_states.items():
                if rs == "画面の外": outside[k] = "5.5訂正"
                elif rs == "見失い": outside[k] = "5.5見失い"  # 番兵: 全ての隠れ枠補完・後処理から除外
                else: outside[k] = None
            for k in free_got.get(n, ()): sure[k] = False  # 名前の無い枠から当て直したコマは確かにしない（--free-names）
            for k, j in forced[n].items():
                if j < P: sure[k] = True  # 使用者が確かめた所
            filled = fill_hidden(boxes, outside)
            n_behind = behind_one(filled, outside, ks, pth, BOX, ok, H) if a.behind_one else 0  # SAMURAI の contain はその後（本番と同じ順）
            empty = [False] * K
            wsel = [bool(m < P and weak[k, m]) for k, m in zip(ks, pth)]  # 弱い候補（一部しか見えない人）を選んだコマ
            state = [("見失い" if retro_states.get(k) == "見失い" else
                      (("画面の外（%s）" % outside[q]) if outside[q] else
                       ("隠れている" if m == H else "見えている"))) for q, (k, m) in enumerate(zip(ks, pth))]

            def dump(path_, bx, extra):
                out = {"t": Tk, "box": [[round(v, 1) for v in b] if b is not None else None for b in bx], "state": state,
                       "watch": {"sure": sure, "根拠なし": empty, "弱い候補": wsel, "一瞬": [bool(m == G) for m in pth],
                                 **({"名前の無い枠から": [k in free_got.get(n, ()) for k in ks]} if a.free_names else {})}, "j": [int(m) if m < P else -1 for m in pth],
                       "競り": [round(float(Cs[n][k, m]), 3) if m < P else None for k, m in zip(ks, pth)],  # 一瞬（G）は j −1・競り None（道筋は決めたままにする）
                       "params": {**vars(a), "名前": n, "追い始め": starts.get(n), **extra}}
                json.dump(out, open(path_, "w"), ensure_ascii=False)
            used = 0; sam_file = None; sam_used = set(); rejected = {"遠い": 0, "広い": 0, "別の人": 0}
            if a.samurai != "none" and "隠れている" in state:
                nos = MID / f"{n}_追跡_SAMURAIなし.json"; dump(nos, filled, {"SAMURAI": None})
                sam_file = MID / f"{n}_SAMURAI_隠れ.json"
                if a.samurai == "auto":
                    if not os.path.exists(SPY):
                        print("SAMURAI の環境が無いので使わない:", SPY); sam_file = None
                    else:
                        w.progress(JOB, 40 + 58 * i / len(redo), f"{n} の隠れている区間を SAMURAI で読んでいる（{i + 1}/{len(redo)}）")
                        with w.timer(STAGE, 装置="GPU", 名前=n, 段="4 SAMURAI（隠れている区間だけ）") as tm:
                            r_ = subprocess.run([SPY, os.path.join(HERE, "track_samurai.py"), "--work", a.work, "--name", n,
                                                 "--hidden-from", str(nos), "--out", str(sam_file)], capture_output=True, text=True,
                                                encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
                            if r_.returncode != 0:
                                print(r_.stdout[-1500:], r_.stderr[-1500:]); print(n, "SAMURAI が失敗したので使わない"); sam_file = None
                            else:
                                sj = json.load(open(sam_file)); tm.update({"SAMURAI の計算": sj.get("秒数"), "読んだコマ": len(sj.get("t", [])),
                                                                         "GPUの記憶の最大MB": sj.get("GPUの記憶の最大MB")})
                elif not sam_file.exists():
                    print(n, "前に読んだ SAMURAI が無い:", sam_file); sam_file = None
            if sam_file:
                with w.timer(STAGE, 装置="CPU", 名前=n, 段="5 SAMURAI の枠を当てる"):
                    SB = samurai_boxes(sam_file, T, near=a.sam_near, obj_min=a.sam_obj_min)
                    R = None
                    for q, (k, m) in enumerate(zip(ks, pth)):
                        if m != H or SB[k] is None or outside[q] is not None or filled[q] is None: continue
                        if a.sam_comp > -9:  # 本番と同じく、SAMURAI の四角の中の人の競りで決める（見分けAI を動画から出す）
                            import cv2
                            from reid import ReID
                            if R is None: R = ReID(); capv = cv2.VideoCapture(str(w.video()))
                            capv.set(cv2.CAP_PROP_POS_FRAMES, int(Z["frame"][k])); okv, fr = capv.read()
                            f = R.feature(fr, SB[k]) if okv else None
                            if f is None: continue
                            sims = np.array([float((g @ f).max()) if len(g) else -1 for g in GF]); pi = names.index(n)
                            if sims[pi] - np.delete(sims, pi).max() < a.sam_comp: continue
                        elif not crop_ok(SB[k], VW, VH): continue
                        if a.sam_check and (why_ := sam_reject(filled[q], SB[k], k, BOX, ok, Cs[n], a.sam_far, a.sam_wide, a.sam_other)):
                            rejected[why_] += 1; continue  # 乗り移ったらしい枠は使わず、予測の枠のまま
                        filled[q] = contain(filled[q], SB[k], a.sam_lower); used += 1; sam_used.add(q)
            n_follow = 0; n_blend = 0; n_persp = 0
            if a.follow_hider:  # SAMURAI を使えなかったコマは、前後をつなぐ予測（と前の1人の真後ろ）の代わりに隠した人の後ろの枠（本番と同じ順）
                fh_ = follow_hider(filled, outside, ks, pth, BOX, ok & ~weak if a.hider_strong else ok, H, a.hider_iou, a.hider_jump, a.hider_jump_x, G, a.hider_front, {'no': False, 'yes': True}.get(a.hider_cover, a.hider_cover), a.hider_start_cover)
                for q, b_ in fh_.items():
                    if q not in sam_used: filled[q] = b_; n_follow += 1
                if a.hider_end_blend: n_blend = end_blend(filled, fh_, outside, pth, H, sam_used, a.retro if a.retro > 0 else 1e9)
                if a.hider_persp > 0:
                    det_ = np.nan_to_num(Z["det"][..., 4], nan=-1.0)
                    n_persp = persp_fix(filled, [q for q in fh_ if q not in sam_used], ks, BOX, ok & (det_ >= 0.5), Z["parts"][..., -1].astype(bool), a.hider_persp, a.hider_persp_max)
            n_retro = 0
            if a.retro > 0:  # 夜間 2026-12-06 Task 5（意見 D）: 見つかった所から遡って、隠れている区間の後ろの方を訂正する
                rv = follow_hider(filled[::-1], outside[::-1], ks[::-1], pth[::-1], BOX, ok & ~weak if a.hider_strong else ok, H, a.hider_iou,
                                  a.hider_jump, a.hider_jump_x, G, None, {'no': False, 'yes': True}.get(a.hider_cover, a.hider_cover))
                # --hider-start-cover は遡りには入れない（入れると逆向きの枠が区間の始めまで届き、区間ごと置き換えて隠れ始めで跳ぶ。2:17.89 のmember_d 200 px）
                bwd = {K - 1 - q: b_ for q, b_ in rv.items()}
                q = 0
                while q < K:
                    if pth[q] != H or outside[q] is not None: q += 1; continue
                    e = q
                    while e < K and pth[e] == H and outside[e] is None: e += 1
                    if q > 0 and e < K and filled[e - 1] is not None and filled[e] is not None:
                        f_, g_ = filled[e - 1], filled[e]; h_ = max(g_[3] - g_[1], 1.0)
                        dist = float(np.hypot((f_[0] + f_[2]) / 2 - (g_[0] + g_[2]) / 2, f_[3] - g_[3]))
                        if dist >= a.retro * h_ and (e - 1) in bwd:
                            f0 = e - 1
                            while f0 - 1 >= q and (f0 - 1) in bwd: f0 -= 1
                            def dd(x):
                                if filled[x] is None: return 1e9
                                b1, b2 = filled[x], bwd[x]
                                return float(np.hypot((b1[0] + b1[2]) / 2 - (b2[0] + b2[2]) / 2, b1[3] - b2[3]))
                            x0 = min(range(f0, e), key=dd) if f0 > q else f0
                            if a.retro_no_visible > 0 and f0 == q:
                                # 2026-12-08 朝（使用者が 4 枚を見た答え）: 区間の頭まで全部置き換えるときだけにする。途中から置き換えるとき
                                # （member_a 2:05.6。見え直す前はmember_dの後ろで重なるのが当たり前）にかけると正しい遡りまで止めた
                                # --retro-no-visible（2026-12-08 朝。使用者「見えているほかの人に重ねない」）: 逆向きの枠が、そのコマで見えている
                                # ほかの人の枠と重なり（IoU）retro_no_visible 以上なら、そこまでは置き換えない（その後ろから置き換える）。
                                # 2:17.89 のmember_d: 逆向きが区間の頭まで届き、見えているmember_kの体へ 200 px 跳んでいた（SAMURAI の枠はmember_lの後ろで正しかった）。
                                # 「SAMURAI で追えたコマを残す」形はmember_g 1:30・member_a 2:05 で SAMURAI の枠の方が見えている人に重なっていたので採らない
                                def on_vis(x):
                                    k_ = ks[x]; b_ = bwd[x]
                                    return any(paths[o][k_] < P and iou(b_, BOX[k_, paths[o][k_]]) >= a.retro_no_visible for o in names if o != n)
                                hit = [x for x in range(x0, e) if on_vis(x)]
                                if hit: x0 = hit[-1] + 1
                            for x in range(x0, e): filled[x] = bwd[x]; n_retro += 1
                    q = e
            if a.reappear_gate > 0:
                q = 0
                while q < K:
                    if pth[q] != H: q += 1; continue
                    e = q
                    while e < K and pth[e] == H: e += 1
                    jmp = None  # 隠れている区間の中と見え直しのコマで、隣のコマとの飛び（遡りが直前の数コマを見え直し側に置き換えることがある。2:20.89 のmember_d）
                    if e < K and pth[e] < P and q > 0:
                        for x in range(q + 1, e + 1):
                            f_, g_ = filled[x - 1], filled[x]
                            if f_ is None or g_ is None or (a.reappear_sam_only and (x - 1) not in sam_used): continue
                            dcx = abs((f_[0] + f_[2]) / 2 - (g_[0] + g_[2]) / 2); wmax = max(f_[2] - f_[0], g_[2] - g_[0])
                            if dcx > a.reappear_gate * wmax and (jmp is None or dcx > jmp[0]): jmp = (dcx, wmax)
                    if jmp:
                        dcx, wmax = jmp
                        if True:
                            x = e
                            while x < K and pth[x] < P:
                                rg_new.append({"名前": n, "k": int(ks[x]), "j": int(pth[x]), "t": round(float(T[ks[x]]), 3)}); x += 1
                            print(f"  見え直しの飛び: {n} {T[ks[e]]:.2f} 秒 {dcx:.0f} px（枠の幅 {wmax:.0f}）→ {x - e} コマを選べなくする", flush=True)
                    q = e
            n_foot = foot_behind(filled, outside, ks, pth, BOX, ok, H, a.foot_margin, G=G) if a.foot_behind else 0
            if a.drop_empty: empty = drop_empty(filled, outside, ks, pth, BOX, ok, H, sam_used)
            dump(OUT / f"{n}_追跡.json", filled, {"SAMURAI": str(sam_file.relative_to(w.dir)) if sam_file else None, "SAMURAIを使ったコマ": used,
                                                 "SAMURAIの乗り移りとして使わなかったコマ": rejected, "隠した人の後ろに付いていったコマ": n_follow,
                                                 "前の1人の真後ろに置いたコマ": n_behind, "根拠なしのコマ": sum(empty),
                                                 "一瞬見えたとして拾ったコマ": len(glb), "足元を隠した人より奥へ上げたコマ": n_foot, "遡って訂正したコマ": n_retro,
                                                 **({"見え直した枠へ直線で寄せたコマ": n_blend} if a.hider_end_blend else {}), **({"遠近で下端を合わせたコマ": n_persp} if a.hider_persp > 0 else {})})
            if a.dump:
                np.savez_compressed(MID / f"{n}_調べ.npz", C=Craw[n], Cg=Cg, Cs=Cs[n], path=np.array(pth), T=T, glimpse_box=np.array([glb.get(q, [np.nan] * 4) for q in range(K)], float))
            st = state
            summary[n] = {"見えている": round(100 * st.count("見えている") / K, 1), "隠れている": round(100 * st.count("隠れている") / K, 1),
                          "画面の外": round(100 * sum(1 for x in st if x.startswith("画面の外")) / K, 1),
                          "確か": round(100 * sum(sure) / K, 1), "SAMURAIを使ったコマ": used,
                          "真後ろに置いた": n_behind, "根拠なし": sum(empty), "弱い候補": sum(wsel), "一瞬": len(glb), "足元を奥へ": n_foot}
            print(n, summary[n], flush=True)
            w.progress(JOB, 40 + 58 * (i + 1) / len(redo), f"{n} 済み（{i + 1}/{len(redo)}）")
        # ---- ぶつかり.json と改善の記録
        fix_log["まとまり（直らなかった）"] = groups = []
        for e in fix_log["直らなかった"]:
            g = next((g for g in groups if g["2人"] == e["2人"] and e["t"] - g["t1"] <= 0.5), None)
            if g: g["t1"] = e["t"]; g["コマ"] += 1
            else: groups.append({"2人": e["2人"], "t0": e["t"], "t1": e["t"], "コマ": 1})
        json.dump(fix_log, open(OUT / "ぶつかり.json", "w"), ensure_ascii=False, indent=1)
        if groups and not a.out_dir:  # 試し（--out-dir）のときは改善の記録に入れない
            from progress_log import record
            for g in groups:
                record(w, STAGE, "ぶつかり", 分類="おかしな所", 時刻=g["t0"], 名前="・".join(g["2人"]), once=True,
                       値={"t0": g["t0"], "t1": g["t1"], "コマ": g["コマ"]}, メモ="2人とも見えていて同じ所を指す（ぶつかりの直しで直らなかった）")
        tm_all.update({"人": redo, "ぶつかり": [len(hits0), len(hits)], "候補": a.cands, **({"弱い候補": weak_log} if weak_log else {}),
                       **({"名前の無い枠": {k_: v for k_, v in free_log.items() if k_ not in ("当てた", "名前の無い枠", "説明")}} if free_log else {})})
    if not a.out_dir:  # 試し（--out-dir）は段階を済みにしない
      w.stage_done(STAGE, 人数=len(redo), ぶつかり_直す前=len(hits0), ぶつかり_直した後=len(hits), 秒数=round(time.time() - T0, 1),
                   SAMURAI=a.samurai)
    if a.reappear_gate > 0 and rg_new and a.reappear_pass < 3:  # 飛んだ見え直しを選べなくして、全員を決め直す
        fp = MID / "見え直しの飛び_選べない.json"
        old_ = json.load(open(a.reappear_forbid))["選べない"] if a.reappear_forbid and os.path.exists(a.reappear_forbid) else []
        json.dump({"説明": "track_all.py --reappear-gate が見つけた、1 コマで動けない距離の見え直し（選べない）", "選べない": old_ + rg_new}, open(fp, "w"), ensure_ascii=False, indent=1)
        av = [x for x in sys.argv[1:]]
        for flag in ("--reappear-forbid", "--reappear-pass"):
            if flag in av: i_ = av.index(flag); del av[i_:i_ + 2]
        print(f"[全員を追う] 見え直しの飛び {len(rg_new)} コマを選べなくして決め直す（{a.reappear_pass + 1} 回目）", flush=True)
        subprocess.run([sys.executable, os.path.abspath(__file__), *av, "--reappear-forbid", str(fp), "--reappear-pass", str(a.reappear_pass + 1)], check=True)
        return
    w.progress(JOB, 100, f"全員を追った（{len(redo)}人、ぶつかり {len(hits0)} → {len(hits)}コマ）", done=True)


if __name__ == "__main__":
    try:
        main()
    except (Exception, SystemExit) as e:  # 失敗を 処理.json に残す（画面が「止まっています」のままにならないように。2026-12-05 通し試し）
        _wk = argparse.ArgumentParser(add_help=False); _wk.add_argument("--work"); _wk = _wk.parse_known_args()[0].work
        try:
            if _wk and not (isinstance(e, SystemExit) and e.code in (0, None)): Work(_wk).progress(JOB, 0, "失敗", error=str(e) if isinstance(e, SystemExit) else f"{type(e).__name__}: {e}")
        except Exception: pass
        raise
