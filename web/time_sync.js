(function (root) {
  "use strict";

  const MAX_FRAME_DISTANCE = 0.3;
  const MAX_BLEND_GAP = 1.5;
  const SPEED_LIMIT_GRID_PER_SECOND = 4;

  function finite(n) { return typeof n === "number" && Number.isFinite(n); }
  function cloneBox(box) {
    if (Array.isArray(box)) return box.slice();
    if (box && typeof box === "object") return Object.assign({}, box);
    return box;
  }
  function cloneFrame(frame, index) {
    return Object.assign({}, frame, {
      _sourceIndex: index,
      boxes: (Array.isArray(frame.boxes) ? frame.boxes : []).map(b => Object.assign({}, b, { box: cloneBox(b.box) }))
    });
  }
  function boxArray(value) {
    if (!Array.isArray(value) || value.length < 4 || !value.slice(0, 4).every(finite)) return null;
    return value.slice(0, 4);
  }
  function findBox(frame, correction) {
    if (!frame) return null;
    if (correction.slot != null) return frame.boxes.find(b => String(b.slot) === String(correction.slot)) || null;
    return frame.boxes.find(b => b.id === correction.id) || null;
  }
  function nearestFrame(frames, t) {
    let best = null, distance = Infinity;
    for (const f of frames) {
      if (!finite(f.t)) continue;
      const d = Math.abs(f.t - t);
      if (d < distance) { best = f; distance = d; }
    }
    return distance <= MAX_FRAME_DISTANCE ? best : null;
  }
  function reliableAnchor(box) {
    return !!box && !box.estimated && Array.isArray(box.box) && box.box.length >= 4;
  }
  function addAnomaly(anomalies, code, t, id, description, options) {
    anomalies.push({ code, t: finite(t) ? t : null, id: id == null ? null : id, description, options: options || [] });
  }
  function markCorrection(box, correction) {
    box.manual = true;
    box.correction = correction.kind;
  }
  function blendBoxCorrection(frames, correction, anomalies) {
    const target = nearestFrame(frames, correction.t);
    if (!target) {
      addAnomaly(anomalies, "no-near-frame", correction.t, correction.id, "訂正時刻に近い追跡フレームがありません", []);
      return [];
    }
    const current = findBox(target, correction), nextBox = boxArray(correction.box);
    if (!current || !boxArray(current.box) || !nextBox) {
      addAnomaly(anomalies, "box-target-missing", correction.t, correction.id, "訂正対象の枠が見つからないか、枠の形式が正しくありません", []);
      return [];
    }
    const original = current.box.slice(0, 4), delta = nextBox.map((v, i) => v - original[i]);
    current.box = nextBox.slice(); markCorrection(current, correction);
    const id = current.id, before = [], after = [];
    for (const frame of frames) {
      if (frame === target || !finite(frame.t)) continue;
      const b = frame.boxes.find(x => x.id === id);
      if (!reliableAnchor(b)) continue;
      if (frame.t < target.t) before.push({ frame, box: b });
      else if (frame.t > target.t) after.push({ frame, box: b });
    }
    before.sort((a, b) => b.frame.t - a.frame.t);
    after.sort((a, b) => a.frame.t - b.frame.t);
    const left = before[0], right = after[0];
    let changed = [target];
    if (!left || !right || target.t - left.frame.t > MAX_BLEND_GAP || right.frame.t - target.t > MAX_BLEND_GAP) {
      addAnomaly(anomalies, "blend-anchor-missing", target.t, id, "訂正した枠を前後の追跡へ自然につなぐ近いアンカーがありません。今回は訂正コマだけ反映するか、訂正を破棄してください", ["訂正コマだけ反映"]);
      return changed;
    }
    const startT = left.frame.t, endT = right.frame.t;
    for (const frame of frames) {
      if (frame === target || !finite(frame.t) || frame.t < startT || frame.t > endT) continue;
      const b = frame.boxes.find(x => x.id === id);
      if (!b || !boxArray(b.box)) continue;
      const w = frame.t < target.t
        ? (frame.t - startT) / Math.max(1e-9, target.t - startT)
        : (endT - frame.t) / Math.max(1e-9, endT - target.t);
      if (w <= 0) continue;
      b.box = b.box.slice(0, 4).map((v, i) => v + delta[i] * Math.min(1, w));
      b.reprocessed = true;
      changed.push(frame);
    }
    return changed;
  }
  function identityCorrection(frames, correction, anomalies) {
    const start = nearestFrame(frames, correction.t);
    if (!start) {
      addAnomaly(anomalies, "no-near-frame", correction.t, correction.id, "訂正時刻に近い追跡フレームがありません", []);
      return [];
    }
    const target = findBox(start, correction);
    if (!target || !correction.id) {
      addAnomaly(anomalies, "identity-target-ambiguous", correction.t, correction.id, "訂正する追跡枠が特定できません。枠番号または元の人物名が必要です", []);
      return [];
    }
    if (correction.otherId && correction.otherId === correction.id) {
      addAnomaly(anomalies, "identity-noop", correction.t, correction.id, "入れ替える2人が同じです", []);
      return [];
    }
    const slot = correction.slot == null ? target.slot : correction.slot;
    if (slot == null && !correction.otherId) {
      addAnomaly(anomalies, "identity-slot-required", correction.t, correction.id, "訂正を後続フレームへ引き継ぐには、追跡番号または入れ替える相手が必要です", []);
      return [];
    }
    const changed = [];
    let begun = false;
    for (const frame of frames) {
      if (!finite(frame.t) || frame.t < start.t) continue;
      const subject = slot != null
        ? frame.boxes.find(b => String(b.slot) === String(slot))
        : frame.boxes.find(b => b.id === correction.id || b.id === correction.otherId);
      if (!subject) continue;
      if (!begun) begun = frame.t >= start.t;
      if (frame !== start && begun && subject.manual) break; // 次の人手アンカーで伝播を止める
      if (correction.otherId) {
        for (const b of frame.boxes) {
          if (b.manual && frame !== start) continue;
          if (b.id === correction.id) { b.id = correction.otherId; b.reprocessed = true; }
          else if (b.id === correction.otherId) { b.id = correction.id; b.reprocessed = true; }
        }
      } else {
        subject.id = correction.id; subject.reprocessed = true;
      }
      changed.push(frame);
    }
    if (!changed.length) {
      addAnomaly(anomalies, "identity-no-frames", correction.t, correction.id, "訂正対象の追跡番号が後続フレームに見つかりません", []);
      return [];
    }
    for (const frame of changed) {
      const seen = new Set();
      for (const b of frame.boxes) {
        if (!b.id || b.estimated) continue;
        if (seen.has(b.id)) addAnomaly(anomalies, "duplicate-person-id", frame.t, b.id, "同じ人物IDに複数の実検出枠が割り当てられています", []);
        seen.add(b.id);
      }
    }
    return changed;
  }
  function stateCorrection(frames, correction, anomalies) {
    const target = nearestFrame(frames, correction.t);
    if (!target) {
      addAnomaly(anomalies, "no-near-frame", correction.t, correction.id, "訂正時刻に近い追跡フレームがありません", []);
      return [];
    }
    const box = findBox(target, correction);
    if (!box || !correction.state) {
      addAnomaly(anomalies, "state-target-missing", correction.t, correction.id, "状態を訂正する人物または状態値がありません", []);
      return [];
    }
    const changed = [];
    let started = false;
    for (const frame of frames) {
      if (frame.t < target.t) continue;
      const b = frame.boxes.find(x => x.id === box.id);
      if (!b) continue;
      if (frame === target) started = true;
      else if (started && b.manual) break;
      b.state = correction.state;
      if (frame === target) markCorrection(b, correction);
      else b.reprocessed = true;
      changed.push(frame);
    }
    return changed;
  }
  function speedAnomalies(frames, anomalies) {
    // 呼出側がグリッド座標を付けたときだけ、既知の4マス/秒基準で診断する。
    const byId = new Map();
    for (const f of frames) for (const b of f.boxes) {
      const p = b.grid || b.pos;
      if (!b.reprocessed || !b.id || !Array.isArray(p) || p.length < 2 || !finite(f.t)) continue;
      if (!byId.has(b.id)) byId.set(b.id, []);
      byId.get(b.id).push({ t: f.t, p });
    }
    for (const [id, points] of byId) {
      points.sort((a, b) => a.t - b.t);
      for (let i = 1; i < points.length; i++) {
        const dt = points[i].t - points[i - 1].t;
        if (dt <= 0) continue;
        const speed = Math.hypot(points[i].p[0] - points[i - 1].p[0], points[i].p[1] - points[i - 1].p[1]) / dt;
        if (speed > SPEED_LIMIT_GRID_PER_SECOND) addAnomaly(anomalies, "movement-too-fast", points[i].t, id, `移動速度が約${speed.toFixed(1)}マス/秒で、設定上限の${SPEED_LIMIT_GRID_PER_SECOND}マス/秒を超えます`, []);
      }
    }
  }
  function preview(input) {
    input = input || {};
    const anomalies = [];
    const original = Array.isArray(input.frames) ? input.frames : [];
    const frames = original.map(cloneFrame).filter(f => finite(f.t)).sort((a, b) => a.t - b.t);
    const corrections = Array.isArray(input.corrections) ? input.corrections.slice().sort((a, b) => (finite(a && a.t) ? a.t : Infinity) - (finite(b && b.t) ? b.t : Infinity)) : [];
    if (!frames.length) {
      addAnomaly(anomalies, "no-frames", null, null, "再計算する追跡フレームがありません", []);
      return { affectedRange: null, frames: [], anomalies, summary: { changedFrames: 0, corrections: 0, needsReview: true } };
    }
    const changed = new Set();
    for (const correction of corrections) {
      if (!correction || !finite(correction.t)) {
        addAnomaly(anomalies, "invalid-correction", null, null, "訂正時刻が正しくありません", []);
        continue;
      }
      let result = [];
      if (correction.kind === "identity") result = identityCorrection(frames, correction, anomalies);
      else if (correction.kind === "box") result = blendBoxCorrection(frames, correction, anomalies);
      else if (correction.kind === "state") result = stateCorrection(frames, correction, anomalies);
      else addAnomaly(anomalies, "unknown-correction", correction.t, correction.id, "未対応の訂正種別です", []);
      for (const frame of result) changed.add(frame);
    }
    // UI が射影変換を渡した場合、枠の補正後に床座標も更新してから速度異常を調べる。
    // 古い grid を使うと、枠を直したのに速度だけ旧位置で判定してしまう。
    if (typeof input.gridOfBox === "function") {
      for (const frame of frames) for (const box of frame.boxes) {
        if (!box || !Array.isArray(box.box) || !box.box.slice(0, 4).every(finite)) continue;
        try {
          const grid = input.gridOfBox(box.box, frame.t, box);
          if (Array.isArray(grid) && grid.length >= 2 && grid.slice(0, 2).every(finite)) box.grid = grid.slice(0, 2);
        } catch (_) { /* 変換できない枠は座標診断から除く */ }
      }
    }
    speedAnomalies(frames, anomalies);
    const selected = frames.filter(f => changed.has(f));
    const affectedRange = selected.length ? [selected[0].t, selected[selected.length - 1].t] : null;
    const outputFrames = selected.map(f => {
      const out = Object.assign({}, f); delete out._sourceIndex;
      return out;
    });
    return {
      affectedRange,
      frames: outputFrames,
      anomalies,
      summary: { changedFrames: outputFrames.length, corrections: corrections.length, needsReview: anomalies.length > 0 }
    };
  }

  root.認識訂正の時間反映 = Object.freeze({ preview });
})(typeof window !== "undefined" ? window : globalThis);
