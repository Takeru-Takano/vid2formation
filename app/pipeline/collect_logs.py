"""作品ごとの 記録.jsonl を集めて、分類・種類・段階・作品ごとの数と、種類ごとの例を出す。

    python app/pipeline/collect_logs.py [--work 曲]
出力: 画面、ROOT/projects/改善の記録_まとめ.json、ROOT/projects/改善の記録_まとめ.md
"""
import argparse, json, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from project import WORKS, now  # noqa: E402
from common import open  # noqa: E402


def load(work=None):
    names = [work] if work else sorted(p.name for p in WORKS.glob("*") if (p / "記録.jsonl").exists())
    recs = []
    for n in names:
        p = WORKS / n / "記録.jsonl"
        if not p.exists(): continue
        for line in open(p):
            line = line.strip()
            if not line: continue
            try: r = json.loads(line)
            except ValueError: continue
            r.setdefault("曲", n); recs.append(r)
    return recs


def summarize(recs):
    key = lambda r: r.get("日時") or ""
    kinds = {}
    for r in recs: kinds.setdefault((r.get("分類"), r.get("種類")), []).append(r)
    kind_rows = []
    for (c, k), rs in sorted(kinds.items(), key=lambda x: (-len(x[1]), str(x[0]))):
        ex = sorted(rs, key=lambda r: (key(r), r.get("id") or ""), reverse=True)[:3]
        kind_rows.append({"分類": c, "種類": k, "数": len(rs),
                          "例": [{"id": e.get("id"), "曲": e.get("曲"), "時刻": e.get("時刻"), "名前": e.get("名前"), "メモ": e.get("メモ")} for e in ex]})
    cnt = lambda f: dict(sorted(Counter(str(f(r)) for r in recs).items(), key=lambda x: -x[1]))
    return {"作った日時": now(), "件数": len(recs), "分類ごと": cnt(lambda r: r.get("分類")), "段階ごと": cnt(lambda r: r.get("段階")),
            "作品ごと": cnt(lambda r: r.get("曲")), "種類ごと": kind_rows}


def to_md(s):
    L = [f"# 改善の記録のまとめ", "", f"作った日時: {s['作った日時']}　全部で {s['件数']} 件", ""]
    for title, k in (("分類ごと", "分類ごと"), ("段階ごと", "段階ごと"), ("作品ごと", "作品ごと")):
        L += [f"## {title}", "", f"| {title[:-2]} | 数 |", "|---|---|"] + [f"| {a} | {b} |" for a, b in s[k].items()] + [""]
    L += ["## 種類ごと（例は最新3件）", "", "| 分類 | 種類 | 数 | 例（id / 時刻 / 名前 / メモ） |", "|---|---|---|---|"]
    for r in s["種類ごと"]:
        ex = "<br>".join(f"{e['id']} / {e['時刻']} / {e['名前'] or '-'} / {(e['メモ'] or '-')}".replace("|", "/") for e in r["例"])
        L.append(f"| {r['分類']} | {r['種類']} | {r['数']} | {ex} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", help="この曲の作品だけ")
    a = ap.parse_args()
    s = summarize(load(a.work))
    print(f"全部で {s['件数']} 件")
    for t in ("分類ごと", "段階ごと", "作品ごと"):
        print(f"\n[{t}]"); [print(f"  {k:<16}{v:>5}") for k, v in s[t].items()]
    print("\n[種類ごと]")
    for r in s["種類ごと"]:
        print(f"  {r['分類']} / {r['種類']}: {r['数']}")
        for e in r["例"]: print(f"      {e['id']}  {e['時刻']}  {e['名前'] or '-'}  {e['メモ'] or ''}")
    (WORKS).mkdir(exist_ok=True)
    json.dump(s, open(WORKS / "改善の記録_まとめ.json", "w"), ensure_ascii=False, indent=1)
    open(WORKS / "改善の記録_まとめ.md", "w").write(to_md(s))
    print(f"\n書いた: {WORKS / '改善の記録_まとめ.json'} と .md")


if __name__ == "__main__":
    main()
