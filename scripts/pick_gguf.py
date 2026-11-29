#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""재채점 결과로 앱에 넣을 GGUF 를 고른다 — 가이드 10장 3번의 규칙.

  python scripts/pick_gguf.py f9-r1            # outputs/f9-r1-gguf/<양자화>/eval.json · eval_real_dev.json 을 읽는다

규칙: "최고 점수와 1%p 이내인 것 중 가장 작은 파일".
  점수 = 턴 정확도. eval 과 real_dev 를 따로 본다 — **두 시험 모두에서** 그 시험의 최고(세 GGUF 중)와 1%p 이내여야 후보다.
  후보 가운데 파일이 가장 작은 것을 고른다. (두 시험을 어떻게 묶을지는 가이드에 없어 이렇게 정했다.)
어댑터(4비트 · transformers) 점수는 참고로 같이 적는다 — 기준(최고)은 GGUF 세 개 안에서 잡는다.
어댑터와 턴별로 달라진 것(맞다가 틀림 · 틀리다가 맞음)의 개수도 적는다. 결과는 화면과 outputs/<run>-gguf/pick.md 에.
재채점이 아직 안 끝난 양자화가 있으면 고르지 않고 종료 코드 2.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUANTS = ("Q8_0", "Q5_K_M", "Q4_K_M")
MARGIN = 1.0


def load(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def ok_map(doc: dict) -> dict[str, bool]:
    return {r["id"]: bool(r.get("exact_ok") or r.get("text_ok")) for r in doc.get("results") or []}


def main() -> int:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run = sys.argv[1]
    gdir, rdir = ROOT / "outputs" / f"{run}-gguf", ROOT / "outputs" / run
    adapter = {"eval": ok_map(load(rdir / "eval_adapter.json")), "real_dev": {}}
    parts = [p for p in (rdir / "eval_real_dev_159.json", rdir / "eval_real_dev_new30.json") if p.exists()] or [rdir / "eval_real_dev.json"]
    for p in parts:
        adapter["real_dev"].update(ok_map(load(p)))

    table, missing = {}, []
    for q in QUANTS:
        gguf = gdir / f"{run}-{q}.gguf"
        row = {"bytes": gguf.stat().st_size if gguf.exists() else None}
        for name, fn in (("eval", "eval.json"), ("real_dev", "eval_real_dev.json")):
            m = ok_map(load(gdir / q / fn))
            if not m:
                missing.append(f"{q}/{fn}")
                continue
            base = adapter[name]
            common = [k for k in m if k in base]
            row[name] = {"ok": sum(m.values()), "n": len(m), "acc": 100 * sum(m.values()) / len(m),
                         "worse": sum(1 for k in common if base[k] and not m[k]), "better": sum(1 for k in common if not base[k] and m[k]),
                         "compared": len(common)}
        table[q] = row

    lines = [f"# {run} — GGUF 고르기 (가이드 10장 3번)", "",
             "| 구성 | 크기 | eval | 어댑터와 다른 턴 (나빠짐 / 좋아짐) | real_dev | 어댑터와 다른 턴 (나빠짐 / 좋아짐) |",
             "|---|---:|---:|---:|---:|---:|"]
    a_e, a_r = adapter["eval"], adapter["real_dev"]
    if a_e:
        lines.append(f"| 어댑터 (4비트 · transformers) | — | {sum(a_e.values())}/{len(a_e)} ({100 * sum(a_e.values()) / len(a_e):.1f}%) | — | "
                     + (f"{sum(a_r.values())}/{len(a_r)} ({100 * sum(a_r.values()) / len(a_r):.1f}%)" if a_r else "—") + " | — |")

    def cell(d):
        return (f"{d['ok']}/{d['n']} ({d['acc']:.1f}%)", f"{d['worse']} / {d['better']}") if d else ("재지 않음", "—")

    for q in QUANTS:
        r = table[q]
        size = f"{r['bytes'] / 1024 ** 3:.2f}GiB" if r["bytes"] else "—"
        (e1, e2), (r1, r2) = cell(r.get("eval")), cell(r.get("real_dev"))
        lines.append(f"| GGUF {q} | {size} | {e1} | {e2} | {r1} | {r2} |")

    if missing:
        lines += ["", f"아직 재채점이 끝나지 않았습니다: {', '.join(missing)} — 고르지 않습니다."]
        print("\n".join(lines))
        return 2

    best = {name: max(table[q][name]["acc"] for q in QUANTS) for name in ("eval", "real_dev")}
    ok = [q for q in QUANTS if all(best[name] - table[q][name]["acc"] <= MARGIN + 1e-9 for name in ("eval", "real_dev"))]
    pick = min(ok, key=lambda q: table[q]["bytes"])
    lines += ["", f"- 최고 점수: eval {best['eval']:.1f}% · real_dev {best['real_dev']:.1f}%",
              f"- 두 시험 모두 최고와 {MARGIN:g}%p 이내: {', '.join(ok)}",
              f"- 그중 가장 작은 파일: **{pick}** ({table[pick]['bytes'] / 1024 ** 3:.2f}GiB · `{run}-{pick}.gguf`)", ""]
    for q in QUANTS:
        gap = " · ".join(f"{name} −{best[name] - table[q][name]['acc']:.1f}%p" for name in ("eval", "real_dev"))
        lines.append(f"  - {q}: 최고와의 차이 {gap}")
    text = "\n".join(lines) + "\n"
    (gdir / "pick.md").write_text(text, encoding="utf-8", newline="\n")
    (gdir / "pick.json").write_text(json.dumps({"run": run, "pick": pick, "within_margin": ok, "best": best, "table": table},
                                               ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
