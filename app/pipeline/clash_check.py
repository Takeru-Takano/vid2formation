#!/usr/bin/env python3
"""登録の知らせ「同じ名前の仲間が同じ時刻にいる」の確認データと画像を作る部品（製品、2026-12-11）。

server.py の API（/api/clash, /api/clash/frame）から呼ばれ、
同じ名前を付けた複数の仲間が同時に映っているコマ一覧・連続区間・代表コマと、
各コマで「誰と誰が一緒に映っているか」を色分けした枠とラベル付きで描画した JPEG を返す。
"""
import argparse, datetime, json, os, re, sys, threading
from collections import OrderedDict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from project import Work  # noqa: E402
from common import open, font  # noqa: E402
from verify_utils import BONES  # noqa: E402

# 仲間ごとの表示色（HTML 側のバッジ・枠色と完全一致させる）
PALETTE_HEX = ["#22e560", "#ff6b35", "#00d8ff", "#ffd600", "#e040fb", "#ff4081"]
PALETTE_RGB = [(34, 229, 96), (255, 107, 53), (0, 216, 255), (255, 214, 0), (224, 64, 251), (255, 64, 129)]

_DATA_LOCK = threading.Lock()
_DATA_CACHE = OrderedDict()  # work_name -> (sig, data_dict)
_IMG_LOCK = threading.Lock()
_IMG_CACHE = OrderedDict()   # key -> jpeg bytes


def _fmt_t(sec):
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m}:{s:04.1f}"


def _iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    ua = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ub = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter / max(1.0, ua + ub - inter))


def _load_work_data(work_name):
    """人.npz（時刻・コマ番号・枠・骨組み）・かたまり.json・仲間.json を mtime 付きでキャッシュ読み込み"""
    w = Work(work_name)
    paths = [w.path("人.npz"), w.path("かたまり.json"), w.path("仲間.json")]
    sig = tuple(p.stat().st_mtime if p.exists() else 0 for p in paths)
    with _DATA_LOCK:
        hit = _DATA_CACHE.get(work_name)
        if hit and hit[0] == sig:
            _DATA_CACHE.move_to_end(work_name)
            return w, sig, hit[1]
    Z = np.load(w.path("人.npz"))
    t = Z["t"].astype(np.float64)
    frame = Z["frame"].astype(np.int64)
    box = Z["box"].astype(np.float32)
    kp = Z["kp"].astype(np.float32) if "kp" in Z.files else None
    dt = float(Z["step"]) / float(Z["fps"])
    tracks_raw = json.load(open(w.path("かたまり.json")))["かたまり"]
    track = {int(tr["番号"]): [(int(k), int(j)) for k, j in tr["コマ"]] for tr in tracks_raw}
    groups_raw = json.load(open(w.path("仲間.json")))["仲間"]
    group = {int(g["番号"]): g for g in groups_raw}
    track_to_group = {}
    for g in groups_raw:
        gid = int(g["番号"])
        for cid in g.get("かたまり", []):
            track_to_group[int(cid)] = gid
    data = {"t": t, "frame": frame, "box": box, "kp": kp, "dt": dt, "track": track, "group": group, "track_to_group": track_to_group}
    with _DATA_LOCK:
        _DATA_CACHE[work_name] = (sig, data)
        if len(_DATA_CACHE) > 4:
            _DATA_CACHE.popitem(last=False)
    return w, sig, data


def _load_reg(w):
    """登録.json と かたまり上書き辞書 ({tid: 割当名}) を読み込む"""
    p = w.path("登録.json")
    reg = json.load(open(p)) if p.exists() else {}
    track_override = {}
    for ts, v in (reg.get("かたまり") or {}).items():
        try:
            tid = int(ts)
        except (TypeError, ValueError):
            continue
        if v:
            track_override[tid] = str(v)
    return reg, track_override


def _group_frame_tracks(data, gid, name=None, track_override=None):
    """仲間 gid に属するコマの dict: k -> [(j, tid), ...]（かたまり上書きで外れたものは除く）"""
    g = data["group"].get(int(gid))
    if not g:
        return {}
    out = {}
    for cid in g.get("かたまり", []):
        cid = int(cid)
        if track_override and cid in track_override:
            ov = track_override[cid]
            if name:
                if ov != name:
                    continue
            elif ov in ("分からない", "人ではない"):
                continue
        for k, j in data["track"].get(cid, []):
            out.setdefault(k, []).append((j, cid))
    return out


def _build_per_group(data, gids, name, track_override, groups_explicit=False):
    """対象グループごとの k -> [(j, tid), ...] を作る（他グループから name へ上書きされたかたまりも反映）"""
    per_g = {gid: _group_frame_tracks(data, gid, name=name, track_override=track_override) for gid in gids}
    if name and track_override and not groups_explicit:
        owned = set(gids)
        for cid, ov in track_override.items():
            if ov != name:
                continue
            g0 = data["track_to_group"].get(cid)
            if g0 is None or g0 in owned:
                continue
            m = per_g.setdefault(g0, {})
            for k, j in data["track"].get(cid, []):
                m.setdefault(k, []).append((j, cid))
    return per_g, sorted(per_g.keys())


def _group_frames(data, gid):
    """仲間 gid に属する全コマの dict: k -> [j, ...]"""
    return {k: [j for j, _ in pairs] for k, pairs in _group_frame_tracks(data, gid).items()}


def _resolve_groups(w, name=None, groups=None):
    """引数・登録.json から対象の仲間番号リストと名前を解決する"""
    reg = json.load(open(w.path("登録.json"))) if w.path("登録.json").exists() else {}
    gids = []
    if groups:
        for x in groups:
            try:
                gids.append(int(x))
            except (TypeError, ValueError):
                pass
        gids = sorted(set(gids))
    if not gids and name:
        raw = (reg.get("名前") or {}).get(name)
        if raw:
            gids = sorted(set(int(x) for x in raw))
        else:
            for nt in reg.get("知らせ") or []:
                if nt.get("名前") == name and nt.get("種類") == "同じ名前の仲間が同じ時刻にいる":
                    if isinstance(nt.get("値"), dict) and nt["値"].get("仲間"):
                        gids = sorted(set(int(x) for x in nt["値"]["仲間"]))
                    else:
                        m = re.search(r"仲間\s*\[([0-9,\s]+)\]", nt.get("メモ") or "")
                        if m:
                            gids = sorted(set(int(s.strip()) for s in m.group(1).split(",") if s.strip()))
                    break
    if not name and gids:
        for nm, lst in (reg.get("名前") or {}).items():
            if any(g in lst for g in gids):
                name = nm
                break
    return name or "", gids


def clash_info(work_name, name=None, groups=None):
    """同じ名前の仲間が同時に映っているコマ一覧・区間・代表コマを返す"""
    w, _, data = _load_work_data(work_name)
    reg, track_override = _load_reg(w)
    name_candidates = list((reg.get("名前") or {}).keys())
    name, gids = _resolve_groups(w, name=name, groups=groups)
    per_g, eff_gids = _build_per_group(data, gids, name, track_override, groups_explicit=bool(groups))
    if len(eff_gids) < 2:
        return {
            "曲": work_name,
            "名前": name,
            "名前の候補": name_candidates,
            "仲間": [],
            "総コマ数": 0,
            "総秒数": 0.0,
            "dt": round(data["dt"], 4),
            "区間": [],
            "おすすめ": [],
            "かたまりの一覧": [],
            "コマ": [],
        }

    # 候補情報（代表画像・長さ等）
    cand_map = {}
    if w.path("登録の候補.json").exists():
        cand = json.load(open(w.path("登録の候補.json")))
        for c in cand.get("仲間", []):
            cand_map[int(c["番号"])] = c

    all_ks = sorted({k for m in per_g.values() for k in m})
    t_arr, fr_arr, box_arr, dt = data["t"], data["frame"], data["box"], data["dt"]

    track_meta_cache = {}

    def _track_meta(cid):
        m = track_meta_cache.get(cid)
        if m is not None:
            return m
        tr = data["track"].get(cid, [])
        if tr:
            ks = [tk for tk, _ in tr]
            t_start = _fmt_t(float(t_arr[min(ks)]))
            t_end = _fmt_t(float(t_arr[max(ks)]))
        else:
            t_start = ""
            t_end = ""
        m = {
            "かたまり": int(cid),
            "かたまり長さ": round(len(tr) * dt, 1),
            "かたまり開始": t_start,
            "かたまり終了": t_end,
            "かたまりコマ数": len(tr),
            "現在の割当": track_override.get(cid, name),
        }
        track_meta_cache[cid] = m
        return m

    clash_frames = []
    present_gids = set()
    for k in all_ks:
        entries = []
        for gid in eff_gids:
            js = per_g[gid].get(k)
            if not js:
                continue
            j, cid = js[0]
            b = box_arr[k, j]
            if np.isnan(b).any():
                continue
            entries.append({
                "仲間": gid,
                "j": int(j),
                "box": [round(float(v), 1) for v in b],
                **_track_meta(cid),
            })
        if len(entries) >= 2:
            for e in entries:
                present_gids.add(e["仲間"])
            max_iou = 0.0
            for i in range(len(entries)):
                for m_idx in range(i + 1, len(entries)):
                    max_iou = max(max_iou, _iou(entries[i]["box"], entries[m_idx]["box"]))
            clash_frames.append({
                "k": int(k),
                "frame": int(fr_arr[k]),
                "t": round(float(t_arr[k]), 3),
                "時刻表示": _fmt_t(float(t_arr[k])),
                "重なり": round(max_iou, 3),
                "人": entries,
            })

    # 実際に同時出現した仲間を優先して色付け（無い場合は eff_gids のまま）
    active_gids = sorted(present_gids) if present_gids else eff_gids
    color_map = {gid: PALETTE_HEX[i % len(PALETTE_HEX)] for i, gid in enumerate(active_gids)}

    group_meta = []
    for gid in active_gids:
        g = data["group"].get(gid, {})
        c = cand_map.get(gid, {})
        group_meta.append({
            "番号": gid,
            "色": color_map[gid],
            "長さ": round(float(g.get("合計の長さ", c.get("長さ", 0))), 1),
            "かたまり数": len(g.get("かたまり", [])),
            "代表": [v.get("画像") for v in (c.get("代表") or []) if v.get("画像")],
            "代表詳細": [{"画像": v.get("画像"), "k": v.get("k"), "box": v.get("box")} for v in (c.get("代表") or []) if v.get("画像")],
        })

    # 連続区間をまとめる（k の差が 2 以下なら同じ区間）
    runs = []
    for idx, cf in enumerate(clash_frames):
        if not runs or cf["k"] > runs[-1]["終了k"] + 2:
            runs.append({
                "開始idx": idx,
                "終了idx": idx,
                "開始k": cf["k"],
                "終了k": cf["k"],
                "開始t": cf["t"],
                "終了t": cf["t"],
                "開始表示": cf["時刻表示"],
                "終了表示": cf["時刻表示"],
                "コマ数": 1,
            })
        else:
            r = runs[-1]
            r["終了idx"] = idx
            r["終了k"] = cf["k"]
            r["終了t"] = cf["t"]
            r["終了表示"] = cf["時刻表示"]
            r["コマ数"] += 1
    for r in runs:
        r["秒数"] = round(r["コマ数"] * dt, 1)

    # おすすめコマ（最大 6 枚: 時間帯を均等に分けて、重なりが少なく見やすいコマを選ぶ）
    rec_indices = []
    if clash_frames:
        n_pick = min(6, len(clash_frames))
        parts = np.array_split(np.arange(len(clash_frames)), n_pick)
        for part in parts:
            if not len(part):
                continue
            best_i = min((int(i) for i in part), key=lambda i: (clash_frames[i]["重なり"], abs(i - int(part[len(part) // 2]))))
            rec_indices.append(best_i)

    # 同時出現コマに登場したユニークなかたまり一覧（仲間番号, 開始時刻, かたまり番号 順）
    track_agg = {}
    for idx, cf in enumerate(clash_frames):
        iou_val = cf["重なり"]
        k_val = cf["k"]
        for e in cf["人"]:
            tid = int(e["かたまり"])
            rec = track_agg.get(tid)
            if rec is None:
                tr = data["track"].get(tid, [])
                start_sec = float(t_arr[min(tk for tk, _ in tr)]) if tr else float("inf")
                track_agg[tid] = {
                    "tid": tid,
                    "gid": int(e["仲間"]),
                    "start_sec": start_sec,
                    "count": 1,
                    "best_iou": iou_val,
                    "best_idx": idx,
                    "best_k": k_val,
                    "entry": e,
                }
            else:
                rec["count"] += 1
                if iou_val < rec["best_iou"]:
                    rec["best_iou"] = iou_val
                    rec["best_idx"] = idx
                    rec["best_k"] = k_val

    track_list = []
    for rec in sorted(track_agg.values(), key=lambda r: (r["gid"], r["start_sec"], r["tid"])):
        e = rec["entry"]
        gid = rec["gid"]
        track_list.append({
            "かたまり": rec["tid"],
            "仲間": gid,
            "色": color_map[gid],
            "長さ": e["かたまり長さ"],
            "開始": e["かたまり開始"],
            "終了": e["かたまり終了"],
            "コマ数": e["かたまりコマ数"],
            "同時コマ数": rec["count"],
            "代表idx": int(rec["best_idx"]),
            "代表k": int(rec["best_k"]),
            "現在の割当": e["現在の割当"],
        })

    return {
        "曲": work_name,
        "名前": name,
        "名前の候補": name_candidates,
        "仲間": group_meta,
        "総コマ数": len(clash_frames),
        "総秒数": round(len(clash_frames) * dt, 1),
        "dt": round(dt, 4),
        "区間": runs,
        "おすすめ": rec_indices,
        "かたまりの一覧": track_list,
        "コマ": clash_frames,
    }


def _color_for(gid, gids):
    idx = gids.index(gid) if gid in gids else 0
    return PALETTE_RGB[idx % len(PALETTE_RGB)]


def _draw_skeleton_bgr(bgr_img, kp, bh_scaled, ox=0.0, oy=0.0, scale=1.0):
    """BGR 画像上に Halpe26 骨組みを描画する（verify_utils.py の BONES と同一仕様）"""
    if kp is None:
        return
    import cv2
    kp = np.asarray(kp, float)
    if kp.ndim != 2 or kp.shape[0] < 26 or kp.shape[1] < 3:
        return
    th = max(2, int(bh_scaled / 110))
    r = max(3, int(bh_scaled / 70))
    for (a, b), c in BONES:
        if kp[a, 2] > 0.3 and kp[b, 2] > 0.3 and not np.isnan(kp[[a, b], :2]).any():
            pa = (int(round((kp[a, 0] - ox) * scale)), int(round((kp[a, 1] - oy) * scale)))
            pb = (int(round((kp[b, 0] - ox) * scale)), int(round((kp[b, 1] - oy) * scale)))
            cv2.line(bgr_img, pa, pb, c, th, cv2.LINE_AA)
    for q in range(26):
        if kp[q, 2] > 0.3 and not np.isnan(kp[q, :2]).any() and q not in (17, 19):
            pq = (int(round((kp[q, 0] - ox) * scale)), int(round((kp[q, 1] - oy) * scale)))
            cv2.circle(bgr_img, pq, r, (255, 255, 255), -1, cv2.LINE_AA)


def render_clash_frame(work_name, k, groups=None, name="", crop_gid=None, max_w=1280, draw_boxes=True):
    """指定コマ k の映像に、同時に映っている仲間の骨組み・枠・ラベルを描画して JPEG バイト列を返す（draw_boxes=False で写真のみ）"""
    import cv2
    from PIL import Image, ImageDraw

    w, sig, data = _load_work_data(work_name)
    _, track_override = _load_reg(w)
    reg_mtime = w.path("登録.json").stat().st_mtime if w.path("登録.json").exists() else 0
    name, gids = _resolve_groups(w, name=name, groups=groups)
    per_g, eff_gids = _build_per_group(data, gids, name, track_override, groups_explicit=bool(groups))
    gids = eff_gids
    k = int(k)
    if k < 0 or k >= len(data["frame"]):
        raise ValueError(f"コマ番号が範囲外です: {k}")

    draw_boxes = bool(draw_boxes)
    cache_key = (work_name, sig, reg_mtime, k, tuple(gids), name, crop_gid, int(max_w), draw_boxes)
    with _IMG_LOCK:
        cached = _IMG_CACHE.get(cache_key)
        if cached is not None:
            _IMG_CACHE.move_to_end(cache_key)
            return cached

    vp = w.video()
    cap = cv2.VideoCapture(str(vp))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(data["frame"][k]))
    ok, fr = cap.read()
    cap.release()
    if not ok or fr is None:
        raise RuntimeError(f"映像のコマを読み込めませんでした: frame={int(data['frame'][k])}")

    H, W = fr.shape[:2]
    # このコマに存在する対象仲間の枠と人番号 j を集める
    boxes = []
    for gid in gids:
        js = per_g[gid].get(k)
        if not js:
            continue
        j = int(js[0][0])
        b = data["box"][k, j]
        if np.isnan(b).any():
            continue
        boxes.append((gid, [float(v) for v in b], j))

    kp_arr = data.get("kp")
    rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)

    if crop_gid is not None:
        crop_gid = int(crop_gid)
        target = next(((gid, b, j) for gid, b, j in boxes if gid == crop_gid), None)
        if target is None:
            raise ValueError(f"コマ {k} に仲間 {crop_gid} は映っていません")
        gid, b, j = target
        bw, bh = max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])
        x0 = max(0, int(b[0] - bw * 0.45))
        y0 = max(0, int(b[1] - bh * 0.15))
        x1 = min(W, int(b[2] + bw * 0.45))
        y1 = min(H, int(b[3] + bh * 0.12))
        crop = img.crop((x0, y0, x1, y1))
        cw, ch = crop.size
        scale = min(1.0, 420.0 / max(1, ch))
        if scale < 1.0:
            crop = crop.resize((max(1, int(cw * scale)), max(1, int(ch * scale))), Image.Resampling.LANCZOS)
        if draw_boxes:
            if kp_arr is not None and j < kp_arr.shape[1]:
                crop_bgr = cv2.cvtColor(np.array(crop), cv2.COLOR_RGB2BGR)
                _draw_skeleton_bgr(crop_bgr, kp_arr[k, j], bh * scale, ox=x0, oy=y0, scale=scale)
                crop = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
            dr = ImageDraw.Draw(crop)
            col = _color_for(gid, gids)
            bx0 = (b[0] - x0) * scale
            by0 = (b[1] - y0) * scale
            bx1 = (b[2] - x0) * scale
            by1 = (b[3] - y0) * scale
            dr.rectangle([bx0, by0, bx1, by1], outline=col, width=4)
            label = f"仲間 {gid}"
            f = font(18)
            tb = dr.textbbox((0, 0), label, font=f)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            lx = max(2, min(crop.width - tw - 12, bx0))
            ly = by0 - th - 10 if by0 - th - 10 >= 2 else by0 + 4
            dr.rectangle([lx, ly, lx + tw + 10, ly + th + 8], fill=col)
            dr.text((lx + 5, ly + 3), label, font=f, fill=(10, 10, 10))
        out_img = crop
    else:
        scale = min(1.0, float(max_w) / max(1, W))
        if scale < 1.0:
            img = img.resize((max(1, int(W * scale)), max(1, int(H * scale))), Image.Resampling.LANCZOS)
        if draw_boxes:
            if kp_arr is not None and boxes:
                img_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                for gid, b, j in boxes:
                    if j < kp_arr.shape[1]:
                        bh_s = max(1.0, b[3] - b[1]) * scale
                        _draw_skeleton_bgr(img_bgr, kp_arr[k, j], bh_s, ox=0.0, oy=0.0, scale=scale)
                img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            dr = ImageDraw.Draw(img)
            f_lbl = font(max(18, int(24 * scale)))
            f_hdr = font(max(16, int(22 * scale)))

            # 各仲間の枠とラベルを描く
            placed_labels = []
            for gid, b, _ in boxes:
                col = _color_for(gid, gids)
                x0, y0, x1, y1 = b[0] * scale, b[1] * scale, b[2] * scale, b[3] * scale
                # 黒縁＋色枠で見やすくする
                dr.rectangle([x0 - 1, y0 - 1, x1 + 1, y1 + 1], outline=(0, 0, 0), width=6)
                dr.rectangle([x0, y0, x1, y1], outline=col, width=4)
                label = f"仲間 {gid}"
                tb = dr.textbbox((0, 0), label, font=f_lbl)
                tw, th = tb[2] - tb[0], tb[3] - tb[1]
                lx = max(4, min(img.width - tw - 16, x0))
                ly = y0 - th - 12 if y0 - th - 12 >= 44 else y0 + 6
                # ラベル同士が重なる場合は少し下にずらす
                for px0, py0, px1, py1 in placed_labels:
                    if lx < px1 + 4 and lx + tw + 14 > px0 - 4 and ly < py1 + 4 and ly + th + 10 > py0 - 4:
                        ly = py1 + 6
                placed_labels.append((lx, ly, lx + tw + 14, ly + th + 10))
                dr.rectangle([lx, ly, lx + tw + 14, ly + th + 10], fill=col, outline=(0, 0, 0), width=2)
                dr.text((lx + 7, ly + 3), label, font=f_lbl, fill=(10, 10, 10))

            # 左上の情報バー
            who = "・".join(f"仲間{gid}" for gid, _, _ in boxes)
            hdr = f"{_fmt_t(float(data['t'][k]))}（コマ {k}）  {name + '：' if name else ''}{who} が同時に映っています"
            tb = dr.textbbox((0, 0), hdr, font=f_hdr)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            dr.rectangle([8, 8, 8 + tw + 20, 8 + th + 14], fill=(15, 17, 22))
            dr.text((18, 13), hdr, font=f_hdr, fill=(245, 245, 248))
        out_img = img

    bgr = cv2.cvtColor(np.array(out_img), cv2.COLOR_RGB2BGR)
    ok_enc, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok_enc:
        raise RuntimeError("JPEG への変換に失敗しました")
    raw = buf.tobytes()

    with _IMG_LOCK:
        _IMG_CACHE[cache_key] = raw
        if len(_IMG_CACHE) > 128:
            _IMG_CACHE.popitem(last=False)
    return raw


def render_plain_photo(work_name, k, box, mode="check", j=None, overlay=False):
    """指定コマ k の映像から枠・骨組み・暗転・ラベルなしの素の切り抜き JPEG バイト列を返す"""
    import cv2

    w, sig, data = _load_work_data(work_name)
    k = int(k)
    if k < 0 or k >= len(data["frame"]):
        raise ValueError(f"コマ番号が範囲外です: {k}")
    box_f = [float(v) for v in box]
    if len(box_f) != 4:
        raise ValueError(f"box は4要素である必要があります: {box}")

    mode_key = "reg" if mode == "reg" else "check"
    if mode_key == "reg":
        margin = (0.35, 0.08, 0.05)
        max_h, long_side = 360, None
    else:
        margin = (0.8, 0.15, 0.1)
        max_h, long_side = None, 640

    j = None if j is None else int(j)
    overlay = bool(overlay)
    cache_key = ("plain", work_name, sig, k, tuple(round(v, 1) for v in box_f), mode_key, j, overlay)
    with _IMG_LOCK:
        cached = _IMG_CACHE.get(cache_key)
        if cached is not None:
            _IMG_CACHE.move_to_end(cache_key)
            return cached

    vp = w.video()
    cap = cv2.VideoCapture(str(vp))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(data["frame"][k]))
    ok, fr = cap.read()
    cap.release()
    if not ok or fr is None:
        raise RuntimeError(f"映像のコマを読み込めませんでした: frame={int(data['frame'][k])}")

    # 5.5 の遡り比較で対象候補を明示する。AI予測枠にも枠は描き、
    # 人物番号 j がある実検出写真には Halpe26 骨組みも描く。
    if overlay:
        import cv2
        x0, y0, x1, y1 = [int(round(v)) for v in box_f]
        bh = max(1, y1 - y0)
        cv2.rectangle(fr, (x0, y0), (x1, y1), (0, 220, 0), max(3, bh // 90))
        kp_all = data.get("kp")
        if j is not None and 0 <= j < data["box"].shape[1] and kp_all is not None and j < kp_all.shape[1]:
            kp = np.asarray(kp_all[k, j], float)
            th, radius = max(2, bh // 110), max(3, bh // 70)
            for (a0, b0), color in BONES:
                if kp[a0, 2] > 0.3 and kp[b0, 2] > 0.3 and not np.isnan(kp[[a0, b0], :2]).any():
                    cv2.line(fr, tuple(np.rint(kp[a0, :2]).astype(int)), tuple(np.rint(kp[b0, :2]).astype(int)), color, th, cv2.LINE_AA)
            for qi in range(min(26, len(kp))):
                if kp[qi, 2] > 0.3 and not np.isnan(kp[qi, :2]).any() and qi not in (17, 19):
                    cv2.circle(fr, tuple(np.rint(kp[qi, :2]).astype(int)), radius, (255, 255, 255), -1, cv2.LINE_AA)

    H, W = fr.shape[:2]
    x0, y0, x1, y1 = box_f
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    a, b = int(max(0, x0 - margin[0] * bw)), int(max(0, y0 - margin[1] * bh))
    c, d = int(min(W, x1 + margin[0] * bw)), int(min(H, y1 + margin[2] * bh))
    if d <= b or c <= a:
        raise ValueError(f"切り抜き範囲が空です: box={box_f}")
    img = fr[b:d, a:c]

    h, ww = img.shape[:2]
    s = (max_h / h) if max_h else (long_side / max(h, ww))
    if s < 1:
        img = cv2.resize(img, (max(1, round(ww * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)

    ok_enc, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok_enc:
        raise RuntimeError("JPEG への変換に失敗しました")
    raw = buf.tobytes()

    with _IMG_LOCK:
        _IMG_CACHE[cache_key] = raw
        if len(_IMG_CACHE) > 128:
            _IMG_CACHE.popitem(last=False)
    return raw


def _apply_track_overrides(work_name, tids_clean, assign):
    """複数かたまり tids_clean の割当を登録の答え.json へまとめて反映し、登録.json・見本.json・設定.json を最新化する"""
    w = Work(work_name)
    ans_path = w.path("登録の答え.json")
    if not ans_path.exists():
        raise FileNotFoundError("登録の答え.json がありません")
    ans = json.load(open(ans_path))

    assign_str = ("" if assign is None else str(assign)).strip()
    ov = ans.get("かたまり")
    if not isinstance(ov, dict):
        ov = {}
        ans["かたまり"] = ov
    for tid_int in tids_clean:
        if not assign_str:
            ov.pop(str(tid_int), None)
        else:
            ov[str(tid_int)] = assign_str

    # 既存の 登録の答え.json を 履歴/ にタイムスタンプ付きでバックアップしてからアトミック保存
    hist_dir = w.path("履歴")
    hist_dir.mkdir(exist_ok=True)
    backup_path = hist_dir / f"{ans_path.stem}_{datetime.datetime.now():%Y%m%d-%H%M%S}{ans_path.suffix}"
    tmp_path = ans_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(ans, ensure_ascii=False, indent=1), encoding="utf-8")
    ans_path.replace(backup_path)
    os.replace(tmp_path, ans_path)

    # register_people.py の apply_answer で 登録.json・見本.json・設定.json を最新化
    import register_people
    default_args = argparse.Namespace(
        n=9,
        top=0.4,
        alone=0.01,
        views="なし",
        short_ratio=0.3,
        long_unnamed=10.0,
        clash=3,
    )
    used, by_name, unk, notp, unans, _, odd = register_people.apply_answer(w, default_args, quiet=True)
    w.stage_done(
        "3 人の登録",
        人数=len(used),
        仲間=sum(len(v) for v in by_name.values()),
        分からない=len(unk),
        人ではない=len(notp),
        答えなし=len(unans),
        おかしな所=len(odd),
    )

    # 該当作品のキャッシュをクリア
    with _DATA_LOCK:
        _DATA_CACHE.pop(work_name, None)
    with _IMG_LOCK:
        for k in [k for k in _IMG_CACHE if k[0] == work_name or (len(k) > 1 and k[1] == work_name)]:
            _IMG_CACHE.pop(k, None)

    return assign_str, odd


def fix_track(work_name, tid, assign):
    """確認画面から指定かたまり tid の割当を変更し、登録.json・見本.json・設定.json を最新化する"""
    tid_int = int(tid)
    _, odd = _apply_track_overrides(work_name, [tid_int], assign)
    return {"ok": True, "tid": tid_int, "assign": assign, "残り知らせ数": len(odd)}


def fix_tracks_bulk(work_name, tids, assign):
    """確認画面から複数かたまり tids の割当を一括変更し、登録.json・見本.json・設定.json を最新化する"""
    if tids is None or isinstance(tids, (str, bytes)):
        raise ValueError("かたまりが選ばれていません")
    tids_clean = list(dict.fromkeys(int(x) for x in tids))
    if not tids_clean:
        raise ValueError("かたまりが選ばれていません")
    assign_str, odd = _apply_track_overrides(work_name, tids_clean, assign)
    return {
        "ok": True,
        "tids": tids_clean,
        "assign": assign_str,
        "更新数": len(tids_clean),
        "残り知らせ数": len(odd),
    }
