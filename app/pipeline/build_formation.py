#!/usr/bin/env python3
"""製品の段階6「位置とフォーメーション」: 追った人ごとの枠（と体の点）と床の H から、フォーメーション図の JSON を作る（2026-12-05）。

入力（projects/<曲>/ の中。試しでは引数で別の場所から読める）:
  {名前}_追跡.json  … 一人を追う の結果（t, box, state=見えている/隠れている/画面の外（左/右/手前）, watch.sure）
  床.json           … H（映像の画素 → 図のマス）。「隠れの上限」があれば使う
  体の点.npz        … あれば（t, kp[コマ,人,26,3], box[コマ,人,4]。Halpe26）。追った枠と重なる人の足の点を使う
出力: projects/<曲>/フォーメーション.json（本体 sample_song_反転_フォーメーション.json と同じ形。編集画面 ?project=<曲> で開ける）
      projects/<曲>/追跡枠.json（本体 sample_song_反転_追跡枠.json と同じ形。編集画面が映像の枠に使う。--out のときは <out>_追跡枠.json）
      前の版はどちらも projects/<曲>/履歴/ に <名前>_<時刻>_前.json で残す
      前からあれば フォーメーション_<日時>_前.json に名前を変えて残す（人の直しを消さないため）

やること:
  1. 足の位置（床の位置.py・足の位置.py と同じ考え方）
     見えている人 … 枠の一番下の真ん中を H でマスに。足が前の人に隠れた枠（下端が手前の人の枠の中）は、
       体の点があれば「靴底」（足首・かかと・つま先の一番下 + r×胴の長さ）、なければ前の人の 隠れの上限 マス後ろまで
     隠れている人 … 枠から同じように出すが、形を決めるのには使わない（下の 4 の最後の手段）
     画面の外 … 位置なし（左右は壁際に置く。下の 4）
  2. フォーメーションの区切り（フォーメーションを作り直す.py の「進んだ距離」と同じ。ただし形で見る）
     --hold 秒以上、形が変わらない所がフォーメーション。それ以外は移動。
     使用者の決まり「全員がそろって平行に動くだけなら同じフォーメーション」（コミット 3bab26e）: 各コマで全員の
     動きの中央値（全体の平行移動）を引いてから、--pct ％の人が --move マス以上進んだかを見る
  3. 平行移動の扱い（フォーメーションの間は点を動かさない）: 同じ形の間の全体の動きを折れ線（--tol マス）にし、
     止まっている所（--slow マス/秒より遅い）を同じ形のフォーメーション、動いている所を移動にする（形は同じで位置だけずれる）
  4. 点の位置: その間に半分以上見えている人は、見えているコマの中央値（形からの相対位置 + その所の平行移動）
     見えていない人は（フォーメーションを作り直す.py の 4 と本体 JSON に合わせて）
       画面の外（左/右）が半分以上 → 壁際（x=∓--wall）、奥行きは前後の見えていた所から
       画面の外が動画の最後まで続く人 → 退場とみなして点を置かない（本体の最後の形と同じ）
       不在（--absent-from や 設定.json の「不在」）→ 点を置かない
       一人だけ動ける（--absent-from の JSON の free や 設定.json の「動ける」）→ 足元を区切りに入れず（--free-mask）、点は前後の形から補う
         （完成動画では動ける間だけ映像の足元を追う。free_mover.py）
       それ以外（隠れている）→ 同じ人が見えている前後 --reach 秒以内の形から時間で補う（片側だけならその位置）
       それもなければ隠れている枠からの位置
  5. 位置は --grid マス単位に寄せる（編集画面の吸着と同じ 0.5）。平行移動の形が崩れないよう、形と平行移動を別々に寄せる
  6. 移動が速すぎる所（一番遠くまで動く人が --vmax マス/秒 超）は、前後の形の端を削って移動を広げる（作り直す.py の 4c）
  7. おかしな所を改善の記録に残す: 広げても --vmax を超える移動（瞬間移動）、フォーメーションの途中で --jump マス以上動いた人

使い方:
  python pipeline/build_formation.py --work sample_song
  試し: python pipeline/build_formation.py --work sample_song --from-dir 一人を追う_結果 --suffix _まとめて決める.json
          --h-from 映像と図の対応.json --kp sample_song_反転_体の点.npz --names-from sample_song_反転_フォーメーション.json
          --absent-from sample_song_反転_フォーメーション.json --compare sample_song_反転_フォーメーション.json --out 別の.json --no-record
"""
import argparse, datetime, json, os, sys, warnings
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from project import Work, TOOLS  # noqa: E402
from common import open  # noqa: E402
import progress_log  # noqa: E402
import floor_map  # noqa: E402

STAGE = "6 フォーメーション"; JOB = "位置とフォーメーション"  # 処理.json の「処理」は道具の名前（ほかの道具と同じ。2026-12-05 通し試し）
FOOT = [15, 24, 20, 22, 16, 25, 21, 23]  # 足首・かかと・親指・小指（Halpe26、左右）
warnings.simplefilter("ignore", RuntimeWarning)


def tool_path(p):
    """相対パスは app/ から（今いる場所にあればそちら）"""
    if p is None: return None
    p = Path(p)
    return p if p.is_absolute() or p.exists() else TOOLS / p


def fm(x): return f"{int(x // 60)}:{x % 60:05.2f}"


# ---------- 1. 足の位置 ----------
class Feet:
    """足の位置。fm（床の対応.FloorMap）があれば、t（いま見ているコマの時刻）の H を使う（カメラが動く曲。2026-12-09 案 A）"""
    def __init__(self, H, cap, fm=None):
        self.H = np.asarray(H, float); self.cap = cap; self.fm = fm; self.t = None

    def grid(self, x, y):
        H = self.fm.H_at(self.t) if self.fm is not None else self.H
        h = H @ np.array([x, y, 1.0]); return h[:2] / h[2]

    def down_to(self, u, v0, ty, v1=None):
        """2026-12-07（使用者の答え 2:34.8 member_i「member_jの真後ろ」）: 画素の列 u に沿って足元を v0 から下へ動かし、
        図の y が ty になる所（奥行きを抑えた所）のマス座標。y だけを抑えると、高い所の枠の x が遠近で壁の方へずれるため"""
        lo, hi = float(v0), float(v1 if v1 is not None else v0 + 1500)
        if self.grid(u, lo)[1] <= ty: return self.grid(u, lo)
        for _ in range(40):
            m = (lo + hi) / 2
            if self.grid(u, m)[1] > ty: lo = m
            else: hi = m
        return self.grid(u, hi)

    @staticmethod
    def occluder(b, boxes):
        """b の足を隠している手前の人の枠（足の位置.occluder と同じ）"""
        fr = [r for r in boxes if r is not b and r[3] > b[3] + 8 and r[1] < b[3]
              and min(r[2], b[2]) - max(r[0], b[0]) > 0.25 * (b[2] - b[0])]
        return min(fr, key=lambda r: r[3]) if fr else None


def torso(K, th=0.5):
    if min(K[[5, 6, 11, 12], 2]) < th: return None
    return float(np.hypot(*((K[5, :2] + K[6, :2]) / 2 - (K[11, :2] + K[12, :2]) / 2)))


def foot_low(K, th=0.6):
    v = [K[i, 1] for i in FOOT if K[i, 2] >= th]
    return float(max(v)) if v else None


def tracks_boxes(w, T, BOX, ST, ids, src_dir=None):
    """追跡枠.json（本体 sample_song_反転_追跡枠.json と同じ形）: slots d1..（設定.json の名前の順）、t、boxes[コマ][人] = [x1, y1, x2, y2, 点数] か null。
    枠は「見えている」だけ（隠れている・画面の外は null。編集画面が前後から推定する。本体の追跡枠と同じ）。
    点数は 人.npz の det の点数（同じ時刻の、枠が一番重なる人。0.06秒以内・重なり 0.5 以上が無ければ 0.5）"""
    P = w.path("人.npz"); Z = None
    if P.exists():
        z = np.load(P); Z = (z["t"], z["det"])
    boxes = []
    for k in range(len(T)):
        row = [None] * len(ids); i = None
        if Z is not None:
            zt = Z[0]; i = int(np.clip(np.searchsorted(zt, T[k]), 1, len(zt) - 1)); i = i - 1 if abs(zt[i - 1] - T[k]) < abs(zt[i] - T[k]) else i
            if abs(zt[i] - T[k]) > 0.06: i = None
        for j in range(len(ids)):
            b = BOX[k][j]
            if b is None or ST[k, j] != "見えている": continue
            sc = 0.5
            if i is not None:
                D = Z[1][i]; best = max(((iou(b, D[m]), m) for m in range(D.shape[0]) if not np.isnan(D[m, 0])), default=(0, -1))
                if best[0] >= 0.5: sc = float(D[best[1], 4])
            row[j] = [round(float(x), 1) for x in b[:4]] + [round(sc, 2)]
        boxes.append(row)
    # 2026-12-07 使用者の確認1: 映像の枠を図の有無ではなく追跡の状態で出すため、人ごとの状態と隠れている枠を持たせる
    #   state[コマ] = 人の数の文字列（v 見えている・h 隠れている・l/r/f 画面の外（左・右・手前）・o 映っていない・x 戻らない・- 追跡なし）
    #   hidden[コマ][人] = 隠れている人の推定の枠 [x1, y1, x2, y2] か null
    CODE = {"見えている": "v", "隠れている": "h", "画面の外（左）": "l", "画面の外（右）": "r", "画面の外（手前）": "f",
            "画面の外（映っていない）": "o", "画面の外（戻らない）": "x"}
    code = lambda s: CODE.get(str(s), "o" if str(s).startswith("画面の外") else "-")
    state = ["".join(code(ST[k, j]) for j in range(len(ids))) for k in range(len(T))]
    hidden = [[([round(float(x), 1) for x in BOX[k][j][:4]] if BOX[k][j] is not None and ST[k, j] == "隠れている" else None)
               for j in range(len(ids))] for k in range(len(T))]
    out = {"mirrored": True, "slots": list(ids), "t": [round(float(x), 3) for x in T], "boxes": boxes,
           "state": state, "hidden": hidden,
           "notes": [f"{datetime.datetime.now():%Y-%m-%d %H:%M} build_formation.py（段階6）が追跡の「見えている」枠から作った。点数は 人.npz の det",
                     "state[コマ] = 人ごとの追跡の状態（v 見えている・h 隠れている・l/r/f 画面の外 左・右・手前・o 映っていない・x 戻らない・- なし）、hidden[コマ][人] = 隠れている人の推定の枠。"
                     "編集画面は state があれば映像の枠を追跡の状態で出す（図の有無と切り離す。2026-12-07 使用者の確認1）"]}
    # 夜間 2026-12-06 Task 2（意見 A）: 名前の無い人の枠（track_all.py --free-names が当てなかった、確かな候補）。編集画面が灰色の点線で出す
    fp = (src_dir or w.dir) / "名前の無い枠.json"
    if fp.exists():
        free = [[] for _ in T]; TT = np.asarray(T, float)
        for e in json.load(open(fp)).get("名前の無い枠", []):
            for t_, b_, d_ in zip(e["t"], e["box"], e.get("det") or [None] * len(e["t"])):
                k = int(np.argmin(np.abs(TT - t_)))
                if abs(TT[k] - t_) <= 0.06: free[k].append([round(float(x), 1) for x in b_[:4]] + [d_, e.get("理由")])
        out["free"] = free
        out["notes"].append("free[コマ] = 名前の無い人の枠 [x1, y1, x2, y2, 確からしさ, 当てなかった理由]（track_all.py --free-names の 名前の無い枠.json）")
    return out


def keep_old(w, p):
    """前の版を projects/<曲>/履歴/<名前>_<時刻>_前.json に移す"""
    if not p.exists(): return
    h = w.path("履歴"); h.mkdir(exist_ok=True)
    keep = h / f"{p.stem}_{datetime.datetime.now():%Y%m%d-%H%M%S}_前{p.suffix}"; os.replace(p, keep)
    print(f"  前の版を残した: 履歴/{keep.name}")


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0: return 0.0
    i = w * h; return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def main():
    ap = argparse.ArgumentParser(description="追った人の枠と床の H から、フォーメーション図の JSON を作る（段階6）")
    ap.add_argument("--work", required=True, help="作品（曲）の名前")
    ap.add_argument("--from-dir", help="追跡の JSON を読む場所（既定: 作品のフォルダ）")
    ap.add_argument("--suffix", default="_追跡.json", help="追跡の JSON の名前の後ろ（{名前}{suffix}）")
    ap.add_argument("--h-from", help="H を読む JSON（既定: 作品の 床.json）")
    ap.add_argument("--kp", help="体の点の npz（既定: 作品の 体の点.npz があれば）。none で使わない")
    ap.add_argument("--names-from", help="名前がまだ登録されていないとき、この JSON の dancers を使う")
    ap.add_argument("--absent-mask", action=argparse.BooleanOptionalAction, default=True, help="不在（はけ）の人の足元を、区切り（止まっているか）の計算から外す（2026-12-09 使用者。--no-absent-mask で前のとおり）")
    ap.add_argument("--absent-from", help="この JSON の absent（不在）を使う（id は dancers の名前で読み替える）")
    ap.add_argument("--free-mask", action=argparse.BooleanOptionalAction, default=True,
                    help="一人だけ動ける（free。形の中にいるが振りをせず歩く人）の足元を、区切り（止まっているか）の計算から外す"
                         "（2026-12-09。不在と同じやり方。free は --absent-from の JSON の free と 設定.json の「動ける」から読む。--no-free-mask で前のとおり）")
    ap.add_argument("--hold", type=float, default=1.0, help="フォーメーションとみなす最短の時間（秒）")
    ap.add_argument("--move", type=float, default=0.5, help="形の位置からこのマス以上進んだら移動")
    ap.add_argument("--begin", type=float, default=0.25, help="これ以下ならまだ動き出していない（移動の始まりをさかのぼる）")
    ap.add_argument("--smooth", type=float, default=1.0, help="位置をなめらかにする時間（秒）")
    ap.add_argument("--pct", type=float, default=60, help="何％の人の動きで判断するか")
    ap.add_argument("--tol", type=float, default=0.3, help="全体の平行移動を折れ線にするときの許し（マス）")
    ap.add_argument("--min-part", type=float, default=0.3, help="同じ形の平行移動で分けた形のうち、これより短い（秒）ものは形にしない（2026-12-08 夜 要るフォーメーションの答え）。0 で前のまま")
    ap.add_argument("--still-scan", type=float, default=0.2, help="同じ形で全体が動いている所の中で、--hold 秒以上この幅（マス）に収まる所を止まっている形に足す（2026-12-08 夜 採用の記録 88。要る形の取りこぼし 確かめる用 2/6→1/6・区切りのずれ 7→6。0 で切）")
    ap.add_argument("--slow", type=float, default=0.2, help="これより遅い全体の動き（マス/秒）は止まっているとみなす")
    ap.add_argument("--reach", type=float, default=8.0, help="隠れている人を前後この秒数以内の形から補う")
    ap.add_argument("--wall", type=float, default=6.0, help="画面の外（左右）の人を置く x（マス）")
    ap.add_argument("--grid", type=float, default=0.5, help="位置を寄せる単位（マス）。0 で寄せない")
    ap.add_argument("--vmax", type=float, default=4.0, help="移動の速さの上限（マス/秒）。超える所は移動を広げ、広げられなければ記録")
    ap.add_argument("--jump", type=float, default=1.0, help="フォーメーションの途中でこのマス以上動いた人を記録")
    ap.add_argument("--rescan", nargs="?", const="all", default="", choices=["", "all", "long"],
                    help="区切りの走査で、形を伸ばした後に切り戻したコマを次の形の候補に戻す（既定は切。2026-12-07 夜間 Task 3a の試し）。"
                         "long: 切り戻したコマが hold 以上あるときだけ戻す（2026-12-08 夜間 セッション5 の試し）。2026-12-08 夜 α の案 long＋--rescan-min 4＋--merge-same 0.56 は、区切りの答え g39（2:08.96 で形が変わる）を前の形にまとめてしまうので既定にしない（採用の記録 90）")
    ap.add_argument("--rescan-min", type=float, default=0.0,
                    help="--rescan long で戻す切り戻しの長さの下限（秒）。0 で --hold（前のまま）。2026-12-08 夜 要るフォーメーションの答え（思いついた元は確かめる用 g9 0:32.03 の取りこぼし）")
    ap.add_argument("--merge-same", type=float, default=0.0,
                    help="前のフォーメーションから全員の位置の動き（平均。マス）がこれ未満で、間が --merge-gap 秒未満のフォーメーションは作らない（前とほとんど変わらない形。"
                         "2026-12-08 夜 要るフォーメーションの答え 学ぶ用 g8・g10 から。0 で切）")
    ap.add_argument("--merge-gap", type=float, default=1.0, help="--merge-same で比べる前のフォーメーションとの間の上限（秒）")
    ap.add_argument("--merge-how", default="extend", choices=["drop", "extend"], help="--merge-same で作らない形を、drop: 移動に回す／extend: 前の形を伸ばす")
    ap.add_argument("--merge-keep", default="first", choices=["first", "longer", "last"],
                    help="--merge-same --merge-how extend で 2 つの形を 1 つにするとき、点の位置をどちらの形から取るか。first: 前の形（前のまま）／"
                         "longer: 止まっている時間が長い方／last: 後の方（2026-12-09 夜間 Task 6 案 2-b。g38 と g39 をまとめて前を残すと g39 で名前違いになった）")
    ap.add_argument("--keep-names", type=float, default=0.0,
                    help="続く 2 つの形で、平行移動を引くと並びが同じ（入れ替わりを測る.py と同じ決まり）なのに名前が変わり、入れ替わった人の足元が形の間に"
                         "このマス以上を 1 コマで跳んでいて、その跳びが道のりの --keep-share 以上なら（歩いて交差したのでなく追跡の名前の乗り移り）、後の形の名前を前の形に合わせる"
                         "（2026-12-09 夜間 Task 6 案 1。0 で切。採らない: 1:40.68 は見えないコマの多い人の跳びで本当の入れ替わりを戻し（直した g30 で 3 人名前違い）、"
                         "2:00.62 は追跡の乗り移りが後の形にも続くので入れ替わりが次の形へ移るだけ。直すのは追跡（乗り移り）の方）")
    ap.add_argument("--keep-share", type=float, default=0.6, help="--keep-names の跳びが、形の間の道のりに占める割合の下限")
    ap.add_argument("--sym", type=float, default=0.5,
                    help="左右対称の許し幅（マス）。形の点を x の平均の縦線で折り返し、近い順に組んだ左右の組の差（x と y/2）の平均がこれ以下・"
                         "最大が --sym-max 以下・軸が舞台の中心（x=0）から --sym-axis 以内なら、組を中点で左右対称にそろえて --grid に寄せる"
                         "（2026-12-09 夜間 Task 6 案 7。使用者「おそらく左右対称の所は対称にしてよい。差が大きくないときだけ」。2026-12-09 朝 既定 0.5（使用者 D2: 途中で動いたの数え方を直してから）。0 で切）")
    ap.add_argument("--sym-max", type=float, default=1.0, help="--sym の組の差の最大の上限（マス）")
    ap.add_argument("--sym-axis", type=float, default=0.25, help="--sym の軸（x の平均）と舞台の中心 x=0 の差の上限（マス）")
    ap.add_argument("--seg-x", default="foot", choices=["foot", "hip"],
                    help="区切り（止まっているか）を見るときの横の位置。foot: 枠の下の真ん中（前のまま）、hip: 体の点の腰の真ん中（足を大きく使う振りで足元が左右に動くのを移動と取り違えない。2026-12-09 朝 案 10b。点の位置は foot のまま）")
    ap.add_argument("--rescan-dbg", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--out", help="書き出す先（既定: projects/<曲>/フォーメーション.json）")
    ap.add_argument("--cap-column", nargs="?", const="all", default="behind", choices=["", "none", "all", "hidden", "behind"],
                    help="手前の人に足が隠れた人の足元を抑えるとき、y だけでなく x も合わせる。behind（既定。2026-12-08 夜間 採用の記録 62 で既定にした）は隠れているコマで枠の半分以上が手前の人の枠に入るなら、x を手前の人に合わせる（真後ろ。使用者に教わった「隠れた人は隠している人の後ろにいる」）。"
                         "none（または空）で切＝2026-12-08 より前の出し方。all／hidden は画素の列に沿って下ろす試し（記録 50・51、不採用）")
    ap.add_argument("--no-record", action="store_true", help="改善の記録に書かない（試し）")
    ap.add_argument("--compare", help="比べる図の JSON（人が直した版など）。数字を出す")
    ap.add_argument("--dump", help="足元（t, P, Ps）と区切り（runs, seg）を npz に書き出す（区切りのずれの原因を測るため。既定は出さない）")
    ap.add_argument("--dump-only", action="store_true", help="--dump を書いたらそこで終える（フォーメーションを書かない）")
    a = ap.parse_args()

    w = Work(a.work)
    with w.timer(STAGE, 装置="CPU") as tm:
        w.progress(JOB, 0, "読み込み")
        names = w.names()
        if not names and a.names_from:
            names = [[d["name"], d.get("emoji", "")] for d in json.load(open(tool_path(a.names_from)))["dancers"]]
        if not names: raise SystemExit("名前が登録されていません（--names-from で別の JSON の dancers を使えます）")
        ids = [f"d{i + 1}" for i in range(len(names))]; nm = {d: n for d, (n, _) in zip(ids, names)}
        src_dir = tool_path(a.from_dir) if a.from_dir else w.dir
        hp = tool_path(a.h_from) if a.h_from else w.path("床.json")
        HJ = json.load(open(hp)); FM = floor_map.load(w.dir, floor_path=hp)  # カメラ.json があれば時刻ごとの H
        FE = Feet(HJ["H"], (HJ.get("隠れの上限") or {}).get("value", 1.0), FM if FM is not None and FM.moving else None)
        if FE.fm is not None: print("  カメラが動いている（カメラ.json）→ コマごとに床の対応を直す")

        # 追跡を読む（時刻は全員の和）
        TR = {}
        for d in ids:
            p = src_dir / f"{nm[d]}{a.suffix}"
            if p.exists(): TR[d] = json.load(open(p))
            else: print(f"  追跡がありません: {p}")
        if not TR: raise SystemExit("追跡の JSON が1つもありません")
        T = np.array(sorted({round(x, 3) for v in TR.values() for x in v["t"]})); K = len(T); J = len(ids)
        dt = float(np.median(np.diff(T)))
        BOX = [[None] * J for _ in range(K)]; ST = np.full((K, J), "", dtype=object)
        for j, d in enumerate(ids):
            if d not in TR: continue
            v = TR[d]; ix = np.searchsorted(T, np.round(v["t"], 3))
            for k, b, s in zip(ix, v["box"], v["state"]):
                BOX[k][j] = b; ST[k, j] = s
        VIS = ST == "見えている"; HID = ST == "隠れている"
        OFF = np.full((K, J), "", dtype=object)
        for side in ("左", "右", "手前"): OFF[ST == f"画面の外（{side}）"] = side
        tm["コマ数"] = int(K); tm["人数"] = len(TR)

        # 体の点（追った枠と一番重なる人の点）
        kpath = None if (a.kp or "").lower() == "none" else (tool_path(a.kp) if a.kp else w.path("体の点.npz"))
        KP = [[None] * J for _ in range(K)]
        if kpath and Path(kpath).exists():
            Z = np.load(kpath); zt = Z["t"]; zk = Z["kp"]; zb = Z["box"]
            for k in range(K):
                i = int(np.clip(np.searchsorted(zt, T[k]), 1, len(zt) - 1)); i = i - 1 if abs(zt[i - 1] - T[k]) < abs(zt[i] - T[k]) else i
                if abs(zt[i] - T[k]) > 0.06: continue
                for j in range(J):
                    b = BOX[k][j]
                    if b is None: continue
                    best = max(((iou(b, zb[i, s]), s) for s in range(zb.shape[1]) if not np.isnan(zb[i, s, 0])), default=(0, -1))
                    if best[0] >= 0.5: KP[k][j] = zk[i, best[1]]
            print(f"  体の点: {kpath}（重なった枠 {sum(x is not None for r in KP for x in r)}）")
        else: print("  体の点: なし（枠の下端だけで足の位置を出す）")

        w.progress(JOB, 10, "足の位置")
        # 靴底までの差 r（足が隠れていない見えているコマで、枠の下端 − 足の点 を胴の長さで割った値の中央値）
        R = {j: [] for j in range(J)}
        OCC = np.zeros((K, J), bool)
        for k in range(K):
            bx = [b for b in BOX[k] if b is not None]
            for j in range(J):
                b = BOX[k][j]
                if b is None: continue
                OCC[k, j] = FE.occluder(b, bx) is not None
                if VIS[k, j] and not OCC[k, j] and KP[k][j] is not None:
                    L = torso(KP[k][j]); v = foot_low(KP[k][j])
                    if L and v is not None: R[j].append((b[3] - v) / L)
        rr = {j: (float(np.median(R[j])) if len(R[j]) >= 30 else 0.11) for j in range(J)}
        P = np.full((K, J, 2), np.nan); PH = np.full((K, J, 2), np.nan); QX = np.zeros((K, J, 2)); n_hip = 0
        n_sole = 0
        for k in range(K):
            bx = [b for b in BOX[k] if b is not None]; FE.t = float(T[k])
            for j in range(J):
                b = BOX[k][j]
                if b is None or not (VIS[k, j] or HID[k, j]): continue
                u = (b[0] + b[2]) / 2; p = FE.grid(u, b[3])
                o = FE.occluder(b, bx) if OCC[k, j] else None
                if o is not None:
                    Kp = KP[k][j]; L = torso(Kp) if Kp is not None else None; v = foot_low(Kp) if Kp is not None else None
                    if L and v is not None:
                        p = FE.grid(u, max(v + rr[j] * L, b[3])); n_sole += VIS[k, j]
                    else:
                        q = FE.grid((o[0] + o[2]) / 2, o[3])
                        if (a.cap_column == "all" or (a.cap_column == "hidden" and HID[k, j])) and p[1] > q[1] + FE.cap: p = FE.down_to(u, b[3], q[1] + FE.cap, o[3])
                        elif a.cap_column == "behind" and HID[k, j] and min(o[2], b[2]) - max(o[0], b[0]) >= 0.5 * (b[2] - b[0]):
                            p = np.array([q[0], min(p[1], q[1] + FE.cap)])
                        else: p = np.array([p[0], min(p[1], q[1] + FE.cap)])
                (P if VIS[k, j] else PH)[k, j] = p
                if a.seg_x == "hip" and VIS[k, j] and KP[k][j] is not None and min(KP[k][j][[11, 12], 2]) >= 0.5:
                    uh = float((KP[k][j][11, 0] + KP[k][j][12, 0]) / 2); QX[k, j] = FE.grid(uh, b[3]) - FE.grid(u, b[3]); n_hip += 1
        print(f"  足の位置: 見えている {int(VIS.sum())}（うち靴底 {n_sole}）  隠れている {int(HID.sum())}  画面の外 {int((OFF != '').sum())}")

        absent = []
        for x in (w.settings.get("不在") or []):
            d = next((i for i in ids if nm[i] == x.get("名前")), None)
            if d: absent.append({"id": d, "t0": x["t0"], "t1": x["t1"], "by": "人間", "note": x.get("メモ", "")})
        if a.absent_from:
            Dd = json.load(open(tool_path(a.absent_from))); onm = {x["id"]: x["name"] for x in Dd["dancers"]}
            for x in Dd.get("absent") or []:
                d = next((i for i in ids if nm[i] == onm.get(x["id"])), None)
                if d: absent.append({**x, "id": d})
        # 2026-12-09 使用者「はけている（不在の）人を、今のフォーメーションに関わる人として見ないで。止まっている形の中で動いてもよい」:
        # 不在の時間の足元は区切り（止まっているか）の計算に入れない（--no-absent-mask で前のとおり）
        if a.absent_mask and absent:
            jx = {d: j for j, d in enumerate(ids)}; n_m = 0
            for x in absent:
                j = jx.get(x["id"])
                if j is None: continue
                m = (T >= x["t0"] - 1e-6) & (T <= x["t1"] + 1e-6); n_m += int(m.sum()); P[m, j] = np.nan; PH[m, j] = np.nan
            print(f"  不在の人の足元を区切りから外した: {len(absent)} 件・{n_m} コマ")
        # 2026-12-09 一人だけ動ける（free）: 形の中にいるが振りをせず歩く人（最後の方のmember_bなど）。点は形の点として残すが、
        # 動ける間の足元は区切りに入れない（--no-free-mask で前のとおり）。点の位置は前後の形から補う（下の 4 の「隠れ」と同じ）
        free = []
        for x in (w.settings.get("動ける") or []):
            d = next((i for i in ids if nm[i] == x.get("名前")), None)
            if d: free.append({"id": d, "t0": x["t0"], "t1": x["t1"], "by": "人間", "kind": "動ける", "note": x.get("メモ", "")})
        if a.absent_from:
            for x in Dd.get("free") or []:
                if x.get("by") == "AI案": continue  # AI案（使用者が確定していない）は使わない（2026-12-09 朝）
                d = next((i for i in ids if nm[i] == onm.get(x["id"])), None)
                if d: free.append({**x, "id": d})
        if a.free_mask and free:
            jx = {d: j for j, d in enumerate(ids)}; n_m = 0
            for x in free:
                j = jx.get(x["id"])
                if j is None: continue
                m = (T >= x["t0"] - 1e-6) & (T <= x["t1"] + 1e-6); n_m += int(m.sum()); P[m, j] = np.nan; PH[m, j] = np.nan
            print(f"  動ける人の足元を区切りから外した: {len(free)} 件・{n_m} コマ")
        # ---------- 2. 区切り（形で見る。全体の平行移動は引く） ----------
        w.progress(JOB, 25, "フォーメーションの区切り")
        n = max(0, int(round(a.smooth / 2 / dt)))
        Ps = np.array([np.nanmedian(P[max(0, k - n):k + n + 1], axis=0) for k in range(K)]) if n else P.copy()
        if a.seg_x == "hip":  # 区切りだけ腰の横の位置で見る（点の位置・途中で動いたは Ps のまま）
            Pq = P + QX; Pk = np.array([np.nanmedian(Pq[max(0, k - n):k + n + 1], axis=0) for k in range(K)]) if n else Pq.copy()
            print(f"  区切りを腰で見る: 腰が見えたコマ {n_hip}")
        else: Pk = Ps
        n0 = max(1, int(round(a.hold / dt)))

        def shift(W, ref):
            """各コマの全体の平行移動（形の位置からの動きの中央値）"""
            return np.nanmedian(W - ref, axis=1)

        def stat(W, ref):
            Dd = W - ref; g = np.nanmedian(Dd, axis=1, keepdims=True)
            r = np.hypot(*(Dd - g).transpose(2, 0, 1))
            ok = np.sum(~np.isnan(W[:, :, 0]), axis=0) * 2 >= len(W)
            if ok.sum() < 3: return np.full(len(W), 99.0)
            return np.nan_to_num(np.nanpercentile(r[:, ok], a.pct, axis=1), nan=99)

        runs = []; s = 0
        while s + n0 < K:
            ref = np.nanmedian(Pk[s:s + n0 + 1], axis=0)
            st = stat(Pk[s:s + n0 + 1], ref)
            if st.max() >= a.move or st.max() > a.begin * 2: s += 1; continue
            e = s + n0
            while e + 1 < K and stat(Pk[e + 1:e + 2], ref)[0] < a.move: e += 1
            if e + 1 < K:
                st = stat(Pk[s:e + 1], ref); calm = np.where(st <= a.begin)[0]
                e_cut = s + int(calm[-1]) if len(calm) else s
            else: e_cut = e
            if T[e_cut] - T[s] >= a.hold - 1e-9: runs.append((s, e_cut, ref))
            # --rescan: 切り戻した後のコマ（e_cut+1〜e）を次の形の候補に戻す（既定は伸ばした所の後ろから）
            # --rescan long（2026-12-08 夜間 セッション5）: 切り戻したコマ（e_cut+1〜e）が hold 以上あるときだけ、そこを次の形の候補に戻す。
            #   0:30.11 の形が 31.11 で切り戻されたのに 36.37 まで伸び、0:34.2〜39.0 の止まった所を飲み込んでいた（乗り換えの試しで表に出た）。
            #   短い切り戻し（動き終わりの数コマ）は前のまま飛ばすので、記録 42 の --rescan all で増えた短い形は増えない見込み
            if a.rescan_dbg: print(f"    走査 {fm(T[s])}〜{fm(T[e_cut])}（伸ばした終わり {fm(T[e])}）")
            n_r = max(n0, int(round(a.rescan_min / dt))) if a.rescan_min > 0 else n0
            if a.rescan == "all" or (a.rescan == "long" and e - e_cut >= n_r): s = e_cut + 1
            else: s = e + 1

        # ---------- 3. 平行移動を折れ線にし、止まっている所をフォーメーションに ----------
        def dp(tt, gg, i0, i1, out):
            """Douglas-Peucker（時刻で直線に補った位置からのずれ）"""
            if i1 <= i0 + 1: return
            x = (tt[i0 + 1:i1] - tt[i0]) / max(tt[i1] - tt[i0], 1e-9)
            line = gg[i0] + x[:, None] * (gg[i1] - gg[i0]); err = np.hypot(*(gg[i0 + 1:i1] - line).T)
            m = int(np.argmax(err))
            if err[m] > a.tol:
                dp(tt, gg, i0, i0 + 1 + m, out); out.append(i0 + 1 + m); dp(tt, gg, i0 + 1 + m, i1, out)

        w.progress(JOB, 45, "平行移動と点の位置")
        SEG = []  # (s, e, 形の番号, shape{j: 相対位置}, gk)
        for ri, (s, e, ref) in enumerate(runs):
            g = shift(Pk[s:e + 1], ref); g = np.where(np.isnan(g), 0, g)
            shape = {}
            for j in range(J):
                v = P[s:e + 1, j] - g; ok = ~np.isnan(v[:, 0])
                # 2026-12-06 改善: 区間の半分未満でも2コマ以上見えているなら、遠くの別フォーメーションからの引き継ぎより正確
                if ok.sum() >= 2 or ok.sum() * 2 >= e - s + 1: shape[j] = np.median(v[ok], axis=0)
            tt = T[s:e + 1]; vx = [0]; dp(tt, g, 0, len(g) - 1, vx); vx.append(len(g) - 1); vx = sorted(set(vx))
            still = []
            for i0, i1 in zip(vx, vx[1:]):
                dist = np.hypot(*(g[i1] - g[i0])); still.append(dist < a.tol or dist / max(tt[i1] - tt[i0], 1e-9) < a.slow)
            parts = []  # 止まっている所（コマの範囲）
            for (i0, i1), stl in zip(zip(vx, vx[1:]), still):
                if stl:
                    if parts and parts[-1][1] == i0: parts[-1][1] = i1
                    else: parts.append([i0, i1])
                elif not parts or parts[-1][1] != i0: parts.append([i0, i0])  # 動き出しの点も形の位置に
            if still and not still[-1]: parts.append([vx[-1], vx[-1]])
            if not parts: parts = [[0, len(g) - 1]]
            # 2026-12-08 夜（使用者の要るフォーメーションの答え。手順2）: 動き出し・動き終わりの点だけの短い形（0.08 秒など）は要らない形。
            # --min-part 秒未満の所は形にしない（その形が 1 つも残らないときは一番長い所を残す）
            if a.min_part > 0 and len(parts) > 1:
                keep = [q for q in parts if tt[min(q[1] + (q[1] == q[0]), len(tt) - 1)] - tt[q[0]] >= a.min_part]
                parts = keep or [max(parts, key=lambda q: tt[q[1]] - tt[q[0]])]
            # 2026-12-08 夜（使用者の要るフォーメーションの答え g2 0:10.43）: 全員そろって少しずつ歩いて止まる所は、折れ線（--tol）では
            # 動いている中に埋もれる。動いている所の中で、全体の位置が --hold 秒以上 --still-scan マスの中に収まる所を、止まっている形に足す
            if a.still_scan > 0:
                n_h = max(1, int(round(a.hold / max(tt[1] - tt[0], 1e-9)))) if len(tt) > 1 else 1
                busy = np.zeros(len(g), bool)
                for q0, q1 in parts: busy[q0:q1 + 1] = True
                k = 0; add = []
                while k + n_h < len(g):
                    gw = g[k:k + n_h + 1]  # w は作品（Work）なので使わない
                    if not busy[k:k + n_h + 1].any() and np.hypot(*(gw.max(0) - gw.min(0))) < a.still_scan:
                        m = k + n_h
                        while m + 1 < len(g) and not busy[m + 1] and np.hypot(*(g[k:m + 2].max(0) - g[k:m + 2].min(0))) < a.still_scan: m += 1
                        add.append([k, m]); k = m + 1
                    else: k += 1
                if add: parts = sorted(parts + add)
            for i0, i1 in parts:
                if i1 == i0:  # 動き続けている所の端は1コマの長さにする
                    if i1 + 1 < len(g): i1 += 1
                    else: i0 -= 1
                SEG.append((s + i0, s + i1, ri, shape, np.median(g[i0:i1 + 1], axis=0)))
        if a.merge_same > 0 or a.rescan_dbg:
            # --merge-same（2026-12-08 夜。要るフォーメーションの答え 学ぶ用 g8・g10「前とほとんど変わらない形・移動中」）:
            #   直前に残したフォーメーションと比べ、全員の位置（形＋平行移動）の動きの平均が --merge-same マス未満で、間が --merge-gap 秒未満なら作らない
            out_ = [SEG[0]] if SEG else []
            # --merge-keep: まとめた形の点の位置を取った元の形の長さ（秒）
            rep_len = [float(T[SEG[0][1]] - T[SEG[0][0]])] if SEG else []
            for x in SEG[1:]:
                p_ = out_[-1]; js = [j for j in x[3] if j in p_[3]]
                mv_ = float(np.mean([np.hypot(*((x[3][j] + x[4]) - (p_[3][j] + p_[4]))) for j in js])) if js else 99.0
                gap_ = float(T[x[0]] - T[p_[1]])
                if a.rescan_dbg: print(f"    比べる {fm(T[x[0]])}〜{fm(T[x[1]])}: 前 {fm(T[p_[0]])} から 全員の動き {mv_:.2f} 間 {gap_:.2f}")
                if a.merge_same > 0 and mv_ < a.merge_same and gap_ < a.merge_gap:
                    if a.merge_how == "extend":
                        x_len = float(T[x[1]] - T[x[0]])
                        if a.merge_keep == "last" or (a.merge_keep == "longer" and x_len > rep_len[-1]):
                            out_[-1] = (p_[0], x[1], x[2], x[3], x[4]); rep_len[-1] = x_len
                        else: out_[-1] = (p_[0], x[1], p_[2], p_[3], p_[4])
                    continue
                out_.append(x); rep_len.append(float(T[x[1]] - T[x[0]]))
            if a.merge_same > 0: SEG = out_
        print(f"  形 {len(runs)}個 → フォーメーション {len(SEG)}個（同じ形の平行移動で分けたもの {len(SEG) - len(runs)}）")
        if a.dump:
            # 2026-12-07 夜間 Task 2: 区切りのずれの原因を測る道具（projects/sample_song/段階B_評価/区切りのずれの原因.py）が
            # 段階6 と同じ足元・同じ決まりで測れるよう、足元と区切りを書き出す（既定は書き出さない）
            dp_ = tool_path(a.dump); dp_.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dp_, t=T, P=P, Ps=Ps, ids=np.array(ids), names=np.array([nm[d] for d in ids]),
                                runs=np.array([[s, e] for s, e, _ in runs], int).reshape(-1, 2),
                                seg=np.array([[s, e] for s, e, *_ in SEG], int).reshape(-1, 2),
                                args=json.dumps({k: getattr(a, k) for k in ("hold", "move", "begin", "smooth", "pct", "tol", "slow")}))
            print(f"  足元と区切りを書き出した: {dp_}")
            if a.dump_only: return

        # ---------- 4. 点の位置 ----------
        # 不在（absent）は区切りの前に読む（2026-12-09 使用者「はけている人は、止まっている形の中で動いてもよい」）
        # 画面の外が動画の最後まで続く人（退場）
        exit_t = {}
        for j in range(J):
            k = K - 1
            # 「画面の外（映っていない）」（動画の終わりの暗転など）も画面の外とみなす（2026-12-06 使用者 g53: 映っている3人だけに点）
            while k >= 0 and (OFF[k, j] != "" or str(ST[k, j]).startswith("画面の外") or ST[k, j] == ""): k -= 1  # 追跡の無いコマ（""）も
            if k < K - 1: exit_t[j] = float(T[k + 1])
        snap = (lambda x: round(x / a.grid) * a.grid) if a.grid > 0 else (lambda x: x)
        r2 = lambda p: [round(float(snap(p[0])), 2), round(float(snap(p[1])), 2)]

        def last_seen(j, k0, k1):
            """k0〜k1 の前後で一番近い見えている位置"""
            ok = np.where(~np.isnan(P[:, j, 0]))[0]
            if not len(ok): return None
            i = ok[np.argmin(np.minimum(np.abs(ok - k0), np.abs(ok - k1)))]; return P[i, j]

        NEW, SRC = [], []
        for n_, (s, e, ri, shape, off) in enumerate(SEG):
            t0, t1 = float(T[s]), float(T[e]); pos, src = {}, {}
            for j, d in enumerate(ids):
                if any(x["id"] == d and min(t1, x["t1"]) - max(t0, x["t0"]) > (t1 - t0) / 2 for x in absent): continue
                if j in exit_t and t0 >= exit_t[j] - 1e-6: continue
                if j in shape:
                    pos[d] = [snap(shape[j][0]) + snap(off[0]), snap(shape[j][1]) + snap(off[1])]; src[d] = "映像"; continue
                o = OFF[s:e + 1, j]; side = max(("左", "右", "手前"), key=lambda x: np.sum(o == x))
                if np.sum(o == side) * 2 >= e - s + 1 and side in ("左", "右"):
                    q = last_seen(j, s, e); y = q[1] if q is not None else 0.0
                    pos[d] = [-a.wall if side == "左" else a.wall, y]; src[d] = "画面の外"; continue
                src[d] = "隠れ"; pos[d] = None
            NEW.append({"id": f"g{n_ + 1}", "name": "", "start": round(t0, 3), "end": round(t1, 3), "pos": pos, "by": "AI",
                        "note": f"{a.hold}秒以上 形が変わらない所（全体の平行移動を引いて、{a.pct:.0f}%の人が形の位置から{a.move}マス未満）"
                                + ("。同じ形の平行移動" if sum(1 for x in SEG if x[2] == ri) > 1 else "")})
            SRC.append(src)
        mid = [(f["start"] + f["end"]) / 2 for f in NEW]
        n_carry = n_box = n_none = 0
        for n_, f in enumerate(NEW):
            for d in [d for d, v in SRC[n_].items() if v == "隠れ"]:
                # 2026-12-06 改善: SAMURAI＋隠した人の後ろ追従による隠れ枠（PH）があるなら、
                # 遠くの別フォーメーションからの引き継ぎ（--reach）より優先して使う（2:35 member_i・member_f、0:45 member_m・member_e）
                j = ids.index(d); s, e = SEG[n_][0], SEG[n_][1]; v = PH[s:e + 1, j]; v = v[~np.isnan(v[:, 0])]
                if len(v):
                    f["pos"][d] = list(np.median(v, axis=0)); SRC[n_][d] = "隠れた枠"; n_box += 1; continue
                ok = lambda m: SRC[m].get(d) == "映像" and abs(mid[m] - mid[n_]) <= a.reach
                prv = next((m for m in range(n_ - 1, -1, -1) if ok(m)), None); nxt = next((m for m in range(n_ + 1, len(NEW)) if ok(m)), None)
                if prv is not None and nxt is not None:
                    wgt = (mid[n_] - mid[prv]) / (mid[nxt] - mid[prv]); p = (1 - wgt) * np.array(NEW[prv]["pos"][d]) + wgt * np.array(NEW[nxt]["pos"][d])
                    f["pos"][d] = list(p); SRC[n_][d] = "引き継ぎ"; n_carry += 1; continue
                if prv is not None or nxt is not None:
                    f["pos"][d] = list(NEW[prv if prv is not None else nxt]["pos"][d]); SRC[n_][d] = "引き継ぎ"; n_carry += 1; continue
                q = last_seen(j, s, e)
                if q is not None: f["pos"][d] = list(q); SRC[n_][d] = "近くの見えた所"; n_box += 1
                else: n_none += 1
        for f in NEW: f["pos"] = {d: r2(p) for d, p in f["pos"].items() if p is not None}
        cnt = {}
        for sr in SRC:
            for v in sr.values(): cnt[v] = cnt.get(v, 0) + 1
        print(f"  点の根拠: {cnt}（隠れた人: 前後から引き継いだ {n_carry}、隠れた枠など {n_box}、置けなかった {n_none}）")
        n_dup = sum(len(f["pos"]) - len({tuple(p) for p in f["pos"].values()}) for f in NEW)
        if n_dup: print(f"  注意: 同じマスに重なった点 {n_dup}")

        # ---------- 5b. 名前の引き継ぎ（--keep-names。2026-12-09 夜間 Task 6 案 1） ----------
        # 使用者「一番よくないのは入れ替わり（並びが変わらず全体が動いただけなのに名前が入れ替わる）」。
        # 並びの比べは 入れ替わりを測る.py と同じ（平均の差を引く、距離 √(dx²+(dy/2)²)、最適な組み合わせ、残り 平均≤0.5・最大≤1.25、
        # 名前どおり 1.0 マス以上ずれ・相手の方が 0.5 マス以上近い人＝入れ替わり）。振り付けで本当に入れ替わる所（0:51・1:29）は
        # 足元が歩いて交差する（1 コマの跳びは道のりの 4 割未満）ので、入れ替わった人の誰かが 1 コマで --keep-names マス以上・道のりの
        # --keep-share 以上を跳んだ所（追跡の名前の乗り移り）だけ、後の形の点を前の形の名前に付け替える（その人を含む組み合わせの輪だけ）
        n_keep = 0
        if a.keep_names > 0:
            from scipy.optimize import linear_sum_assignment
            for i in range(len(NEW) - 1):
                f, g = NEW[i], NEW[i + 1]
                cm = sorted(set(f["pos"]) & set(g["pos"]), key=ids.index)
                if len(cm) < 2: continue
                pa = np.array([f["pos"][d] for d in cm], float); pb = np.array([g["pos"][d] for d in cm], float); pb = pb - (pb.mean(0) - pa.mean(0))
                Dm = np.sqrt((pa[:, None, 0] - pb[None, :, 0]) ** 2 + (0.5 * (pa[:, None, 1] - pb[None, :, 1])) ** 2)
                rr_, cc_ = linear_sum_assignment(Dm); res = Dm[rr_, cc_]
                if res.mean() > 0.5 or res.max() > 1.25: continue
                asg = {cm[r_]: cm[c_] for r_, c_ in zip(rr_, cc_)}
                swp = [cm[k] for k in range(len(cm)) if asg[cm[k]] != cm[k] and Dm[k, k] >= 1.0 and Dm[k, k] - Dm[k, cm.index(asg[cm[k]])] >= 0.5]
                if not swp: continue
                m = (T >= f["end"] - 0.5) & (T <= g["start"] + 0.5); jumped = []
                for d in swp:
                    v = P[m, ids.index(d)]; v = v[~np.isnan(v[:, 0])]
                    if len(v) < 2: continue
                    stp = np.hypot(*np.diff(v, axis=0).T)
                    if stp.max() >= a.keep_names and stp.max() >= a.keep_share * stp.sum(): jumped.append(d)
                if not jumped: continue
                ring = set()
                for d in jumped:  # d を含む輪（d の位置に立つ人 → その人の位置に立つ人 …）
                    x = d
                    while x not in ring: ring.add(x); x = asg[x]
                old_p, old_s = dict(g["pos"]), dict(SRC[i + 1])
                for d in ring: g["pos"][d] = old_p[asg[d]]; SRC[i + 1][d] = old_s.get(asg[d])
                n_keep += len(ring)
                print(f"  名前を引き継いだ: {f['id']}→{g['id']} {fm(g['start'])} " + "・".join(f"{nm[d]}←{nm[asg[d]]}の点" for d in sorted(ring, key=ids.index))
                      + f"（跳んだ人 {'・'.join(nm[d] for d in jumped)}）")
        tm["名前の引き継ぎ"] = n_keep

        # ---------- 5c. 左右対称にそろえる（--sym。2026-12-09 夜間 Task 6 案 7） ----------
        # 学ぶ用の直した形 14: 使用者が対称にした 10 形（＋ほぼ対称 g6）は自動の差 平均 ≤0.46・最大 ≤0.92・軸 |x| ≤0.2。
        # 対称でない形は 平均 0.71 以上か軸が中心から 0.85 以上ずれ（g13・g24・g22）。名前は変えず、点の位置だけ動かす
        n_sym = 0; RAW = {}  # そろえる前の点（7. の「途中で動いた」は映像の足元と比べるので、こちらで数える。2026-12-09 朝）
        if a.sym > 0:
            for i, f in enumerate(NEW):
                ds = list(f["pos"])
                if len(ds) < 2 or any(SRC[i].get(d) == "画面の外" for d in ds): continue
                Pm = np.array([f["pos"][d] for d in ds], float); c = float(Pm[:, 0].mean())
                if abs(c) > a.sym_axis: continue
                Mx = 2 * c - Pm[:, 0]
                Dm = np.sqrt((Pm[:, None, 0] - Mx[None, :]) ** 2 + (0.5 * (Pm[:, None, 1] - Pm[None, :, 1])) ** 2)
                used, pairs = set(), []
                for dd, p_, q_ in sorted((Dm[p_, q_], p_, q_) for p_ in range(len(ds)) for q_ in range(p_, len(ds))):  # 近い順に互いの組
                    if p_ in used or q_ in used: continue
                    used |= {p_, q_}; pairs.append((p_, q_, dd))
                err = np.array([dd for p_, q_, dd in pairs for _ in ({p_, q_})])
                if err.mean() > a.sym or err.max() > a.sym_max: continue
                ax = snap(c); new = {}
                for p_, q_, dd in pairs:
                    if p_ == q_: new[ds[p_]] = [ax, Pm[p_, 1]]; continue
                    r_, l_ = (p_, q_) if Pm[p_, 0] >= Pm[q_, 0] else (q_, p_)
                    h = ((Pm[r_, 0] - ax) + (ax - Pm[l_, 0])) / 2; hs = snap(ax + h) - ax
                    if a.grid > 0 and hs < a.grid: hs = a.grid  # 組の 2 人を同じ点にしない
                    y = snap((Pm[r_, 1] + Pm[l_, 1]) / 2)
                    new[ds[r_]] = [ax + hs, y]; new[ds[l_]] = [ax - hs, y]
                if len({(round(p[0], 3), round(p[1], 3)) for p in new.values()}) < len(new): continue  # 重なるならそろえない
                RAW[i] = dict(f["pos"]); f["pos"] = {d: r2(new[d]) for d in ds}; n_sym += 1
                print(f"  左右対称にそろえた: {f['id']} {fm(f['start'])}（組の差 平均 {err.mean():.2f}・最大 {err.max():.2f}、軸 x {c:.2f}→{ax}）")
        tm["左右対称"] = n_sym

        # ---------- 6. 速すぎる移動を広げる ----------
        w.progress(JOB, 70, "移動の速さ")
        n_wide = 0
        for i in range(len(NEW) - 1):
            f, g = NEW[i], NEW[i + 1]
            dmax = max([np.hypot(g["pos"][d][0] - p[0], g["pos"][d][1] - p[1]) for d, p in f["pos"].items() if d in g["pos"]] or [0])
            widened = False
            while dmax / max(g["start"] - f["end"], 1e-3) > a.vmax:
                lf, lg = f["end"] - f["start"], g["end"] - g["start"]
                if max(lf, lg) - dt < a.hold - 1e-9: break
                if lf >= lg: f["end"] = round(f["end"] - dt, 3)
                else: g["start"] = round(g["start"] + dt, 3)
                widened = True
            n_wide += widened

        # ---------- 7. おかしな所 ----------
        odd = []
        for i in range(len(NEW) - 1):
            f, g = NEW[i], NEW[i + 1]; gap = max(g["start"] - f["end"], 1e-3)
            for d, p in f["pos"].items():
                if d not in g["pos"]: continue
                dist = float(np.hypot(g["pos"][d][0] - p[0], g["pos"][d][1] - p[1]))
                if dist / gap > a.vmax:
                    odd.append(("瞬間移動", (f["end"] + g["start"]) / 2, d,
                                {"マス毎秒": round(dist / gap, 1), "距離": round(dist, 2), "秒": round(gap, 2), "前": f["id"], "後": g["id"],
                                 "前の根拠": SRC[i].get(d), "後の根拠": SRC[i + 1].get(d)}))
        for i, f in enumerate(NEW):
            s, e = SEG[i][0], SEG[i][1]
            for d, p in RAW.get(i, f["pos"]).items():
                if SRC[i].get(d) != "映像": continue
                j = ids.index(d); v = Ps[s:e + 1, j]; ok = ~np.isnan(v[:, 0])
                if not ok.any(): continue
                r = np.hypot(v[:, 0] - p[0], v[:, 1] - p[1]); r[~ok] = -1; m = int(np.argmax(r))
                if r[m] >= a.jump:
                    odd.append(("フォーメーションの途中で動いた", float(T[s + m]), d,
                                {"ずれ": round(float(r[m]), 2), "形": f["id"], "形の時間": [f["start"], f["end"]]}))
        odd.sort(key=lambda x: x[1])
        kinds = {}
        for k_, t_, d, v in odd: kinds[k_] = kinds.get(k_, 0) + 1
        print(f"  移動を広げた所 {n_wide}  おかしな所 {kinds or 'なし'}")
        if not a.no_record:
            for k_, t_, d, v in odd:
                progress_log.record(w, STAGE, k_, 分類="おかしな所", 時刻=round(t_, 2), 名前=nm[d], 値=v, 画像=False, once=True)

        # ---------- 書き出し ----------
        w.progress(JOB, 90, "書き出し")
        st = w.settings; Hh = st.get("高さ", 1080)
        D = {"version": 1, "title": st.get("題名", ""),
             "video": {"flip": False, "cropTop": int(st.get("映像の上の行", 0) or 0),
                       "cropBottom": int(max(0, Hh - 1 - st["映像の下の行"])) if st.get("映像の下の行") is not None else 0,
                       "fps": st.get("fps", 30), "file": st.get("動画")},
             "dancers": [{"id": d, "emoji": e, "name": n_} for d, (n_, e) in zip(ids, names)],
             **({"icon": "initial"} if st.get("絵文字") is False else {}),  # 2026-12-09: 絵文字なしの作品は図の丸に頭文字
             "formations": NEW,
             "note": f"{datetime.datetime.now():%Y-%m-%d %H:%M} build_formation.py（段階6）で作った。"
                     f"{a.hold}秒以上 形が変わらない所がフォーメーション（全員そろった平行移動は同じ形）、それ以外は移動。位置は {a.grid}マス単位",
             "idmap": [], "absent": absent, "changes": []}
        if free: D["free"] = free  # free が無いときは前と同じ出力
        out = Path(a.out) if a.out else w.path("フォーメーション.json")
        if not out.is_absolute(): out = Path.cwd() / out
        if not a.out: keep_old(w, out)
        json.dump(D, open(out, "w"), ensure_ascii=False, indent=1)
        # 追跡枠.json（編集画面が映像の枠に使う。2026-12-05 メインの決定）
        tout = out.with_name(f"{out.stem}_追跡枠.json") if a.out else w.path("追跡枠.json")
        TB = tracks_boxes(w, T, BOX, ST, ids, Path(src_dir))
        if not a.out: keep_old(w, tout)
        json.dump(TB, open(tout, "w"), ensure_ascii=False)
        print(f"  追跡枠: {sum(b is not None for r in TB['boxes'] for b in r)}個の枠 → {tout}")
        L = np.array([f["end"] - f["start"] for f in NEW])
        print(f"フォーメーション {len(NEW)}個（長さ 中央 {np.median(L):.1f}秒、{T[0]:.1f}〜{T[-1]:.1f}秒のうち {L.sum():.0f}秒）→ {out}")
        tm["フォーメーション"] = len(NEW); tm["おかしな所"] = len(odd)
    if not a.out: w.stage_done(STAGE, フォーメーション=len(NEW), おかしな所=len(odd))
    w.progress(JOB, 100, f"フォーメーション {len(NEW)}個", done=True)
    if a.compare: compare(D, json.load(open(tool_path(a.compare))), float(T[0]), float(T[-1]))


# ---------- 比べる ----------
ease = lambda x: 2 * x * x if x < 0.5 else 1 - (-2 * x + 2) ** 2 / 2


def drawn(F, t):
    """編集画面と同じ描き方（フォーメーションの間は加減速つきの直線）"""
    for i, f in enumerate(F):
        if f["start"] <= t <= f["end"]: return {d: p for d, p in f["pos"].items() if p}
        if i + 1 < len(F) and f["end"] < t < F[i + 1]["start"]:
            g = F[i + 1]; e = ease((t - f["end"]) / (g["start"] - f["end"]))
            return {d: [p[0] + (g["pos"][d][0] - p[0]) * e, p[1] + (g["pos"][d][1] - p[1]) * e] for d, p in f["pos"].items() if p and g["pos"].get(d)}
    f = F[0] if t < F[0]["start"] else F[-1]
    return {d: p for d, p in f["pos"].items() if p}


def compare(A, B, t0, t1):
    """A（作った図）と B（人が直した図）を t0〜t1 の中で比べる。名前で対応づける"""
    bn = {x["id"]: x["name"] for x in B["dancers"]}; an = {x["id"]: x["name"] for x in A["dancers"]}
    to_a = {i: next((k for k, v in an.items() if v == n), None) for i, n in bn.items()}
    FA = sorted(A["formations"], key=lambda f: f["start"])
    FB = [{**f, "pos": {to_a[d]: p for d, p in f["pos"].items() if to_a.get(d)}} for f in sorted(B["formations"], key=lambda f: f["start"])]
    inr = lambda f: f["end"] >= t0 and f["start"] <= t1
    fa = [f for f in FA if inr(f)]; fb = [f for f in FB if inr(f)]
    print(f"\n=== 比べ（{fm(t0)}〜{fm(t1)}）===")
    print(f"フォーメーションの数: 作った {len(fa)}  比べる図 {len(fb)}")
    ba = np.array([x for f in fa for x in (f["start"], f["end"])]); bb = np.array([x for f in fb for x in (f["start"], f["end"])])
    da = np.array([np.min(np.abs(bb - x)) for x in ba]); db = np.array([np.min(np.abs(ba - x)) for x in bb])
    print(f"区切りの時刻のずれ（作った→比べる図の一番近い区切り）: 中央 {np.median(da):.2f}秒  9割 {np.percentile(da, 90):.2f}秒  1秒超 {int((da > 1).sum())}/{len(da)}")
    print(f"                  （比べる図→作った）: 中央 {np.median(db):.2f}秒  9割 {np.percentile(db, 90):.2f}秒  1秒超 {int((db > 1).sum())}/{len(db)}")
    # 両方が止まっている時刻と、すべての時刻で、同じ人の点の差
    from scipy.optimize import linear_sum_assignment
    ts = np.arange(np.ceil(t0 * 4) / 4, t1, 0.25); both, every, pos_only = [], [], []
    still = lambda F, t: any(f["start"] <= t <= f["end"] for f in F)
    for t in ts:
        pa, pb = drawn(FA, t), drawn(FB, t); ds = sorted(set(pa) & set(pb)); st = still(FA, t) and still(FB, t)
        for d in ds:
            r = float(np.hypot(pa[d][0] - pb[d][0], pa[d][1] - pb[d][1])); every.append((t, d, r))
            if st: both.append((t, d, r))
        if st and ds:  # 名前を無視して位置だけで組んだずれ（形の違い。名前の取り違えは含まない）
            C = np.array([[np.hypot(pa[d][0] - pb[e][0], pa[d][1] - pb[e][1]) for e in ds] for d in ds]); I, Jx = linear_sum_assignment(C)
            pos_only += [(t, ds[i], float(C[i, j])) for i, j in zip(I, Jx)]
    for lab, L in (("両方フォーメーションの時刻", both), ("すべての時刻（移動中は補った位置）", every),
                   ("両方フォーメーションの時刻・名前を無視して位置だけで組む", pos_only)):
        r = np.array([x[2] for x in L])
        print(f"点の位置のずれ（{lab}、{len(r)}点）: 中央 {np.median(r):.2f}マス  9割 {np.percentile(r, 90):.2f}  最大 {r.max():.2f}  1マス超 {100 * np.mean(r > 1):.0f}%")
    # 大きく違う所（1秒ごとにまとめ、ずれの合計が大きい順）
    for lab, LL in (("名前で組む", both), ("位置だけで組む＝形そのものが違う", pos_only)):
        agg = {}
        for t, d, r in LL:
            if r > 1.0: agg.setdefault(int(t), []).append((r, an[d]))
        top = sorted(agg.items(), key=lambda kv: -sum(x[0] for x in kv[1]))[:8]
        print(f"大きく違う所（{lab}。両方フォーメーションの時刻、1マス超の点が多い秒）:")
        for sec, L in sorted(top):
            byn = {}
            for r, n_ in L: byn[n_] = max(byn.get(n_, 0), r)
            print(f"  {fm(sec)}〜  {len(L)}点  " + "、".join(f"{n_} {r:.1f}" for n_, r in sorted(byn.items(), key=lambda x: -x[1])[:5]))
    mis = [(sum(1 for f in fa if f["start"] <= x["end"] and f["end"] >= x["start"]), x) for x in fb]
    gone = [x for c, x in mis if c == 0]
    if gone: print("比べる図にあって作った図で移動になっている形: " + "、".join(f"{fm(x['start'])}〜{fm(x['end'])}" for x in gone[:10]))


if __name__ == "__main__":
    try:
        main()
    except (Exception, SystemExit) as e:  # 失敗を 処理.json に残す（画面が「止まっています」のままにならないように。2026-12-05 通し試し）
        _wk = argparse.ArgumentParser(add_help=False); _wk.add_argument("--work"); _wk = _wk.parse_known_args()[0].work
        try:
            if _wk and not (isinstance(e, SystemExit) and e.code in (0, None)): Work(_wk).progress(JOB, 0, "失敗", error=str(e) if isinstance(e, SystemExit) else f"{type(e).__name__}: {e}")
        except Exception: pass
        raise
