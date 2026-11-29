#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Hugging Face 모델 저장소에 올릴 묶음을 만든다 — 모델 카드(README.md) · SHA256SUMS. 가이드 10장 4번 "올리기"의 준비.

  python scripts/hf_card.py f9-r1 Q4_K_M                 # 올릴 양자화만 적는다 → outputs/f9-r1-gguf/hf/README.md · SHA256SUMS
  python scripts/hf_card.py f9-r1 Q4_K_M Q5_K_M Q8_0     # 여러 개를 올릴 때

숫자는 손으로 적지 않는다 — 전부 결과 파일에서 읽는다:
  outputs/<run>-gguf/<양자화>/eval.json · eval_real_dev.json   재채점 결과 (scripts/eval_gguf.sh)
  outputs/<run>/eval_adapter.json · eval_real_dev*.json          어댑터(4비트 · transformers) 결과
  outputs/<run>-merged/MERGE_INFO.json · outputs/<run>/run.json   병합 · 학습 설정
재채점 결과가 없는 양자화는 표에 "재지 않음" 으로 적는다. GGUF 파일은 복사하지 않는다(업로드 스크립트가 원래 자리에서 올린다).
표의 숫자와 오답 구성은 결과 파일에서 센 값이다. 표준 라이브러리(+ src/common.py)만 쓴다.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from common import normalize_value, parse_tool_call  # noqa: E402 — 채점과 같은 읽기·정규화

GITHUB = "https://github.com/AIM-Output/Univ-Us_AI"
BRANCH = "gpu/qwen3-4b-v2"
ALL_QUANTS = ("Q8_0", "Q5_K_M", "Q4_K_M")


def load(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def score(summary: dict) -> str:
    """'351/358 (98.0%)' — 요약에 맞은 턴 수가 없으면 비율만."""
    if not summary:
        return "재지 않음"
    n = summary.get("n_turns")
    if "n_exact_tool" in summary:
        ok = summary["n_exact_tool"] + summary["n_text_ok"]
        return f"{ok}/{n} ({100 * ok / n:.1f}%)"
    return f"{summary.get('turn_acc', float('nan')):.1f}% ({n}턴)"


DATE_FIELDS = {"start", "end", "from", "to", "due"}
KIND_ORDER = ("공강 배치 인자", "날짜·시각", "분류", "제목", "다른 인자", "다른 도구", "도구를 부르지 않음", "거절하지 않음")


def _diff_fields(exp: dict, pred: dict) -> set[str]:
    out: set[str] = set()
    for k in set(exp) | set(pred):
        a, b = exp.get(k), pred.get(k)
        if isinstance(a, dict) and isinstance(b, dict):
            out |= _diff_fields(a, b)
        elif a != b:
            out.add(k)
    return out


def wrong_kinds(doc: dict) -> dict[str, int]:
    """틀린 턴을 종류별로 센다 — 기대한 답과 모델의 답을 채점과 같은 방식으로 읽어, 어느 칸이 달랐는지로 가른다."""
    kinds: dict[str, int] = {}
    for r in doc.get("results") or []:
        if r.get("exact_ok") or r.get("text_ok"):
            continue
        exp, pred = r.get("expected"), parse_tool_call(r.get("pred_text") or "")
        if not isinstance(exp, dict):
            kind = "거절하지 않음"
        elif pred is None:
            kind = "도구를 부르지 않음"
        elif pred["name"] != exp["name"]:
            kind = "다른 도구"
        else:
            fs = _diff_fields(normalize_value(exp["arguments"]), normalize_value(pred["arguments"]))
            kind = ("공강 배치 인자" if exp["name"] == "open_placement" else "날짜·시각" if fs <= DATE_FIELDS
                    else "분류" if fs == {"category"} else "제목" if fs == {"title"} else "다른 인자")
        kinds[kind] = kinds.get(kind, 0) + 1
    return kinds


def kinds_text(kinds: dict[str, int]) -> str:
    return " · ".join(f"{k} {kinds[k]}" for k in KIND_ORDER if kinds.get(k)) or "없음"


def results_ok(doc: dict) -> tuple[int, int]:
    rs = doc.get("results") or []
    return sum(1 for r in rs if r.get("exact_ok") or r.get("text_ok")), len(rs)


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    run, quants = sys.argv[1], sys.argv[2:]
    gdir = ROOT / "outputs" / f"{run}-gguf"
    out = gdir / "hf"
    out.mkdir(parents=True, exist_ok=True)
    merge = load(ROOT / "outputs" / f"{run}-merged" / "MERGE_INFO.json")
    train = load(ROOT / "outputs" / run / "run.json")
    base = merge.get("base_model_id") or train.get("model_id") or ""
    if not base:
        sys.exit("[중단] 베이스 모델 이름을 찾지 못했습니다 (MERGE_INFO.json · run.json)")

    files = []
    for q in quants:
        p = gdir / f"{run}-{q}.gguf"
        if not p.is_file():
            sys.exit(f"[중단] 파일이 없습니다: {p}")
        known = next((line.split()[0] for line in (gdir / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
                      if line.strip().endswith(p.name)), None) if (gdir / "SHA256SUMS").exists() else None
        digest = sha256(p)
        if known and known != digest:
            sys.exit(f"[중단] {p.name} 의 sha256 이 변환 때 적어 둔 값과 다릅니다 — 파일이 바뀌었습니다")
        files.append({"name": p.name, "quant": q, "bytes": p.stat().st_size, "sha256": digest})

    # 어댑터(평가 기준) 점수 — real_dev 는 한 파일이거나 두 번에 나눠 잰 파일
    ad_eval = load(ROOT / "outputs" / run / "eval_adapter.json")
    a_ok, a_n = results_ok(ad_eval)
    rd_ok = rd_n = 0
    rdir = ROOT / "outputs" / run
    parts = [p for p in (rdir / "eval_real_dev_159.json", rdir / "eval_real_dev_new30.json") if p.exists()] or \
            [p for p in (rdir / "eval_real_dev.json",) if p.exists()]
    for p in parts:
        ok, n = results_ok(load(p))
        rd_ok, rd_n = rd_ok + ok, rd_n + n

    rows = [f"| LoRA 어댑터 (4비트 베이스 · transformers · GPU) | — | {a_ok}/{a_n} ({100 * a_ok / a_n:.1f}%) | "
            + (f"{rd_ok}/{rd_n} ({100 * rd_ok / rd_n:.1f}%)" if rd_n else "재지 않음") + " |"] if a_n else []
    checks = []
    for q in ALL_QUANTS:
        e, r = load(gdir / q / "eval.json"), load(gdir / q / "eval_real_dev.json")
        if not e and not r:
            continue
        size = (gdir / f"{run}-{q}.gguf").stat().st_size / 1024 ** 3 if (gdir / f"{run}-{q}.gguf").exists() else 0
        mark = " **← 이 저장소의 파일**" if q in quants else ""
        rows.append(f"| GGUF {q} (llama.cpp · CPU){mark} | {size:.2f}GiB | {score(e.get('summary') or {})} | {score(r.get('summary') or {})} |")
        for doc in (e, r):
            pc = (doc.get("summary") or {}).get("prompt_check")
            if pc:
                checks.append((q, pc))
    build = next((load(gdir / q / "eval.json").get("summary", {}).get("server", {}).get("build") for q in ALL_QUANTS
                  if (gdir / q / "eval.json").exists()), None)
    same = sum(pc["text_same"] for _, pc in checks)
    total = sum(pc["text_same"] + pc["text_diff"] + pc["text_unknown"] for _, pc in checks)
    # 올리는 파일의 오답 구성 (여러 개를 올리면 가장 작은 파일 기준)
    main_q = min(quants, key=lambda q: (gdir / f"{run}-{q}.gguf").stat().st_size)
    we, wr = wrong_kinds(load(gdir / main_q / "eval.json")), wrong_kinds(load(gdir / main_q / "eval_real_dev.json"))
    wrong_lines = [f"- `{run}-{main_q}.gguf` 의 오답: eval {sum(we.values())}턴 = {kinds_text(we)} / real_dev {sum(wr.values())}턴 = {kinds_text(wr)}."]
    if we.get("공강 배치 인자"):
        wrong_lines.append("- '공강 배치 인자' 는 시험지 정답과 학습 데이터의 표기가 달라서 생긴 것입니다(주를 말하지 않은 요청 — 시험지는 "
                           '`{"range": "this_week"}`, 학습 데이터는 `{}`). 앱은 이 인자를 쓰지 않아 동작은 같습니다.')
    wrong_lines.append("- 앱은 모델이 준 날짜를 다시 검증하고, 쓰기는 미리보기 카드에서 사용자가 확인한 뒤에만 실행합니다.")

    lora = train.get("args") or {}
    tok = train.get("token_len") or {}
    file_rows = "\n".join(f"| `{f['name']}` | {f['quant']} | {f['bytes'] / 1024 ** 3:.2f}GiB ({f['bytes']:,}바이트) | `{f['sha256']}` |" for f in files)
    main_file = files[-1]["name"] if len(files) > 1 and any(f["quant"] == "Q4_K_M" for f in files) else files[0]["name"]
    card = f"""---
license: apache-2.0
base_model: {base}
base_model_relation: finetune
language:
- ko
pipeline_tag: text-generation
tags:
- gguf
- llama.cpp
- function-calling
- tool-calling
- korean
---

# {run} — 유니버스(Univ-Us) F9 자연어 대화 모델 (GGUF)

Korean function-calling model for the Univ-Us (WE-Meet) desktop app: one Korean sentence in, one of 11 schedule tools (with arguments) or a refusal out. `{base}` fine-tuned with QLoRA, merged, and quantized to GGUF for CPU inference with llama.cpp.

유니버스(Univ-Us · WE-Meet 프로젝트) 데스크톱 앱의 **F9 자연어 대화**가 쓰는 모델입니다. 사용자의 한국어 한 문장을 받아
**도구 11개 중 하나를 고르고 인자를 채웁니다**(일정 등록·수정·삭제·조회, 졸업요건·출결·과제·시험 조회, 수집 실행, 화면 이동, 공강 배치).
앱이 할 수 없는 요청은 거절 문장으로 답합니다. 범용 대화 모델이 아닙니다.

- 베이스: [`{base}`](https://huggingface.co/{base}) (Apache-2.0)
- 방식: QLoRA(r={lora.get('lora_r', merge.get('lora_r'))} · alpha={merge.get('lora_alpha')}) 학습 → 어댑터를 4비트로 줄이지 않은 베이스 가중치에 합침(float16) → GGUF → 양자화
- 학습 코드 · 데이터 생성기 · 평가 도구: [{GITHUB.split('github.com/')[1]}]({GITHUB}) 의 `{BRANCH}` 브랜치
- 앱: [AIM-Output/26-WE-Meet-Project](https://github.com/AIM-Output/26-WE-Meet-Project) (`F9_Chat_agent/`)

## 파일

| 파일 | 양자화 | 크기 | sha256 |
|---|---|---|---|
{file_rows}

앱은 파일을 내려받은 뒤 크기와 sha256 이 위 값과 같은지 확인하고 씁니다.

## 쓰는 법 (llama.cpp)

```bash
llama-server -m {main_file} --host 127.0.0.1 --port 8080 -c 8192 -np 1 --reasoning off
```

**`--reasoning off` 가 꼭 있어야 합니다.** 학습할 때 프롬프트 끝에 빈 생각 블록(`<think>\\n\\n</think>\\n\\n`)을 붙였고, 이 옵션이 같은 프롬프트를 만듭니다.

요청은 OpenAI 호환 `POST /v1/chat/completions` 입니다 — `temperature` 0 · `max_tokens` 256 · 도구 11개([`tools/f9_tools.json`]({GITHUB}/blob/{BRANCH}/tools/f9_tools.json), `x-kind` 는 떼고 보냅니다).

```json
{{
  "model": "univus-f9",
  "temperature": 0,
  "max_tokens": 256,
  "messages": [
    {{"role": "system", "content": "오늘은 2026-11-27(금) 14:30 입니다. 주 시작은 월요일입니다.\\n당신은 유니버스(Univ-Us) 앱의 일정 도우미입니다. 일정 쓰기(등록·수정·삭제)는 미리보기만 만들고 실행은 사용자 확인 뒤 서버가 합니다. 숫자는 직접 계산하지 않고 도구 결과에 있는 값만 말합니다. 모르면 모른다고 답합니다. e클래스 마감·학사일정·수업은 바꿀 수 없습니다."}},
    {{"role": "user", "content": "내일 오후 3시 스터디 2시간"}}
  ],
  "tools": [ "…도구 11개…" ]
}}
```

답은 `message.content` 에 글로 옵니다(llama-server 는 이 모양을 `tool_calls` 로 바꿔 주지 않습니다 — 받는 쪽에서 읽습니다).

```
<tool_call>{{"name": "create_event", "arguments": {{"category": "study", "end": "2026-11-28T17:00", "start": "2026-11-28T15:00", "title": "스터디"}}}}</tool_call>
```

**프롬프트는 학습 때와 한 글자도 다르지 않아야 합니다.**

- system 글은 위 모양 그대로입니다(첫 줄의 날짜·요일·시각만 지금 값으로). 도구 정의도 그대로 보냅니다.
- 수정·삭제는 두 번 묻습니다(`list_events` → 결과 → `update_event`/`delete_event`). 두 번째 요청에서 앞 턴은 OpenAI 모양(`tool_calls`)이 아니라
  위 `<tool_call>…</tool_call>` 한 줄을 `content` 로 넣은 assistant 메시지로 보냅니다(이름 먼저 · 인자는 키 정렬 · 줄바꿈 없음). 도구 결과는 `role: tool` 메시지입니다.

## 평가

같은 시험지를, 앱이 부르는 길 그대로(llama-server `chat/completions` · greedy) 다시 채점했습니다. 턴 정확도 = 도구와 인자가 모두 맞은 도구 턴 + 맞게 거절한 턴.

| 구성 | 크기 | eval (합성 문장 {a_n}턴) | real_dev (사람이 쓴 문장 {rd_n}턴) |
|---|---:|---:|---:|
{chr(10).join(rows)}

- eval: 학습 데이터와 겹치지 않게 떼어 둔 합성 문장. real_dev: 팀원이 직접 쓴 문장(학습에 쓰지 않음).
- llama.cpp `{build}` · Windows x64 CPU 빌드.{f' 재채점한 턴 {total}개 가운데 {same}개에서 llama-server 가 만든 프롬프트가 학습 때의 프롬프트와 글자 단위로 같았습니다.' if total else ''}
{chr(10).join(wrong_lines)}

## 학습

| | |
|---|---|
| 데이터 | 한국어 합성 문장 {train.get('n_rows', 0):,}행(학습 쌍 {train.get('n_pairs', 0):,}개) — 말투 틀 × 날짜·시각·제목 슬롯, 정답 날짜는 코드로 계산 |
| 설정 | 4비트 QLoRA · r={lora.get('lora_r')} · {lora.get('epochs')} epoch · LR {lora.get('lr')} · 한 step {int(lora.get('batch', 1)) * int(lora.get('grad_accum', 1))}개 · 최대 길이 {lora.get('max_seq')} 토큰 · 정답 부분만 손실 |
| 입력 길이 | 토큰 중앙값 {tok.get('p50')} · 최대 {tok.get('max')} (system 안내 + 도구 11개 정의가 약 2,000 토큰) |
| 결과 | {train.get('global_step')} step · train loss {train.get('train_loss', 0):.4f} |

## 한계

- CPU 로 돌리면 처음 보는 입력에 수십 초가 걸립니다(입력 약 2,000 토큰의 대부분이 도구 정의입니다). 같은 분 안의 다음 요청은 앞부분을 재사용해 빠릅니다.
- 날짜·시각 계산이 틀릴 수 있습니다(양자화 전 어댑터로 잰 진단에서는 정답이 그 달의 말일·1일일 때 특히 약했습니다). 받는 쪽에서 날짜를 다시 검증하세요.
- 일정의 분류(category)를 문장 속 낱말에 끌려 고르는 경우가 있습니다(예: '학과' 가 들어가면 학업으로).
- 위 system 글 · 도구 정의와 다른 프롬프트에서는 시험하지 않았습니다.

## 라이선스

Apache-2.0 (베이스 모델 `{base}` 와 같음).
"""
    (out / "README.md").write_text(card, encoding="utf-8", newline="\n")
    (out / "SHA256SUMS").write_text("".join(f"{f['sha256']}  {f['name']}\n" for f in files), encoding="utf-8", newline="\n")
    (out / "files.json").write_text(json.dumps({"run": run, "files": files}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"모델 카드 → {out / 'README.md'}")
    for f in files:
        print(f"  {f['name']}  {f['bytes']:,}바이트  sha256 {f['sha256']}")
    missing = [q for q in ALL_QUANTS if not (gdir / q / "eval.json").exists() or not (gdir / q / "eval_real_dev.json").exists()]
    if missing:
        print(f"[주의] 재채점 결과가 아직 없는 양자화: {', '.join(missing)} — 표가 비어 있습니다. 재채점이 끝난 뒤 다시 실행하세요.")


if __name__ == "__main__":
    main()
