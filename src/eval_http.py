#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""F9 평가 (HTTP) — llama-server 에 올린 GGUF 를 **앱이 부르는 길 그대로** 채점한다 (가이드 10장 3번 "재채점").

  python src/eval_http.py --base_url http://127.0.0.1:18080/v1 --data data/f9/eval.jsonl \\
      --out outputs/f9-r1-gguf/Q4_K_M/eval.md --label "f9-r1 Q4_K_M" --tokenizer outputs/f9-r1-merged

`src/eval.py` 와 같은 것
  · 같은 행 · 같은 턴(모든 assistant 턴, teacher forcing) · 같은 채점 함수(`eval.score_turn`) · 같은 출력 파일 모양
    → `scripts/compare_runs.py` · `real_report.py` · `date_rule.py apply` 가 이 결과 json 을 그대로 읽는다.
다른 것
  · 모델을 직접 올리지 않는다. OpenAI 호환 `POST {base_url}/chat/completions` 로 묻는다 — 요청 본문은 앱(`F9_Chat_agent/chat/llm.py`)과 같다:
        {"model", "messages", "temperature": 0, "max_tokens": 256, "stream": false, "tools"}
  · 앞선 assistant 턴(도구 호출)은 학습 때와 같은 글 `<tool_call>{…}</tool_call>` 로 펴서 보낸다(`common.flatten_tool_calls`).
    OpenAI 모양(tool_calls)으로 보내면 서버의 chat template 이 줄바꿈을 넣어 학습 때와 다른 프롬프트가 된다.
  · 답은 `message.tool_calls` 가 있으면 그것을, 없으면 `message.content` 안의 `<tool_call>…</tool_call>` 을 읽는다(앱과 같은 순서).

프롬프트 확인 (가이드 10장 6번)
  `--tokenizer <합친 모델 폴더>` 를 주면, 턴마다 서버가 만든 프롬프트(`POST /apply-template`)가 학습·평가 때의 프롬프트
  (`common.render_chat`)와 글자 단위로 같은지, 서버가 센 입력 토큰 수가 같은지 본다. 다르면 요약에 개수를 적는다.

오래 걸린다(CPU 로 처음 보는 입력 하나에 20~40초) — 끊겨도 같은 명령을 다시 실행하면 한 턴부터 이어서 한다(`<out>.partial.jsonl`).
같은 system 글(같은 기준시각)끼리 붙여서 보낸다 — 서버가 앞부분을 다시 읽지 않아 빨라진다. 결과 순서는 파일 순서 그대로다.
표준 라이브러리만 쓴다(프롬프트 확인을 켤 때만 transformers 의 토크나이저를 읽는다).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval as f9eval  # noqa: E402 — score_turn · 표 머리글을 그대로 쓴다 (torch 는 f9eval.main 안에서만 읽는다)
from common import (ensure_dir, expected_call, flatten_tool_calls, load_jsonl, load_tools,  # noqa: E402
                    render_chat, tool_call_text)

ROOT = Path(__file__).resolve().parents[1]
_pct, _f, HEADER = f9eval._pct, f9eval._f, f9eval.HEADER


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base_url", required=True, help="OpenAI 호환 주소. 예: http://127.0.0.1:18080/v1")
    ap.add_argument("--api_key", default="", help="서버가 키를 요구할 때만")
    ap.add_argument("--model", default="univus-f9", help="요청의 model 값 (llama-server 는 무시한다)")
    ap.add_argument("--data", default=str(ROOT / "data" / "f9" / "eval.jsonl"))
    ap.add_argument("--tools", default=str(ROOT / "tools" / "f9_tools.json"))
    ap.add_argument("--out", required=True, help="결과 .md 경로 (.json · summary_row_*.md 가 옆에 생긴다)")
    ap.add_argument("--label", default="GGUF", help="비교표 행 이름 (예: f9-r1 Q4_K_M)")
    ap.add_argument("--limit", type=int, default=0, help="행 수 제한. 0=전부")
    ap.add_argument("--max_tokens", type=int, default=256)
    ap.add_argument("--timeout", type=float, default=600.0, help="요청 하나의 제한 시간(초)")
    ap.add_argument("--tokenizer", default="", help="합친 모델 폴더(또는 토크나이저 폴더). 주면 프롬프트가 학습 때와 같은지 본다")
    ap.add_argument("--gguf", default="", help="채점하는 GGUF 파일 경로 — 주면 크기와 sha256 을 결과에 적는다")
    ap.add_argument("--resume", type=int, default=1, help="1=끊긴 곳부터 이어서(기본) · 0=처음부터")
    return ap.parse_args()


class Client:
    def __init__(self, base_url: str, api_key: str, timeout: float):
        self.base = base_url.rstrip("/")
        self.root = re.sub(r"/v1$", "", self.base)
        self.key, self.timeout = api_key, timeout

    def _call(self, url: str, body: dict | None, timeout: float | None = None) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, headers=headers, method="POST" if body is not None else "GET")
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def chat(self, body: dict) -> dict:
        last: Exception | None = None
        for wait in (0, 5, 20):                      # 서버가 잠깐 바쁠 때만 다시 — 3번 다 실패하면 멈춘다
            if wait:
                time.sleep(wait)
            try:
                return self._call(f"{self.base}/chat/completions", body)
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:500]
                if e.code < 500:
                    sys.exit(f"[중단] 서버가 요청을 거절했습니다 (HTTP {e.code}): {detail}")
                last = RuntimeError(f"HTTP {e.code}: {detail}")
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                last = e
        sys.exit(f"[중단] 서버에 연결할 수 없습니다 ({self.base}): {last}")

    def props(self) -> dict:
        try:
            return self._call(f"{self.root}/props", None, timeout=10)
        except Exception:  # noqa: BLE001 — llama-server 가 아니면 없다
            return {}

    def apply_template(self, messages: list[dict], tools: list[dict]) -> str | None:
        try:
            return self._call(f"{self.root}/apply-template", {"messages": messages, "tools": tools}, timeout=30).get("prompt")
        except Exception:  # noqa: BLE001
            return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def answer_text(message: dict) -> tuple[str, str]:
    """서버 응답의 message → (채점에 쓸 글, 어디서 읽었나). 앱과 같은 순서: tool_calls 가 있으면 그것, 없으면 content."""
    tcs = message.get("tool_calls") or []
    if tcs:
        fn = (tcs[0] or {}).get("function") or {}
        return tool_call_text(str(fn.get("name")), fn.get("arguments") or {}), "tool_calls"
    return str(message.get("content") or ""), "content"


def main() -> None:
    args = parse_args()
    tools, kinds = load_tools(args.tools)
    rows = load_jsonl(args.data, limit=args.limit or None)
    client = Client(args.base_url, args.api_key, args.timeout)
    props = client.props()
    server = {"build": props.get("build_info"), "model_path": Path(str(props.get("model_path") or "")).name or None,
              "ftype": props.get("model_ftype")}
    data_sha = sha256_file(Path(args.data))

    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)

    # 채점할 턴 목록 — 파일 순서로 번호를 매기고, 보낼 때만 같은 system 글끼리 붙인다
    jobs = []
    for ri, row in enumerate(rows):
        msgs, tl = row["messages"], row.get("tools") or tools
        turn = 0
        for i, m in enumerate(msgs):
            if m.get("role") != "assistant":
                continue
            jobs.append({"order": len(jobs), "row": ri, "i": i, "turn": turn, "id": f"{row.get('id')}#t{turn}", "tools": tl})
            turn += 1
    send_order = sorted(jobs, key=lambda j: (str(rows[j["row"]]["messages"][0].get("content")), j["order"]))

    out = Path(args.out)
    ensure_dir(out.parent)
    partial = out.with_suffix(".partial.jsonl")
    head = {"_head": True, "data_sha256": data_sha, "server": server, "model": args.model, "max_tokens": args.max_tokens}
    done: dict[str, dict] = {}
    if args.resume and partial.exists():
        lines = [json.loads(x) for x in partial.read_text(encoding="utf-8").splitlines() if x.strip()]
        if not lines or {k: lines[0].get(k) for k in head} != head:
            sys.exit(f"[중단] {partial} 이 다른 조건(데이터·서버 모델)에서 만든 것입니다. 지우거나 --resume 0 으로 다시 시작하세요.")
        done = {r["id"]: r for r in lines[1:]}
    else:
        partial.write_text(json.dumps(head, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"평가 {len(rows)}행 · assistant 턴 {len(jobs)}개 · {args.base_url} · 서버 {server} · 이어서 {len(done)}턴"
          f" · 프롬프트 확인 {'켬' if tok else '끔'}", flush=True)
    t_start, n_new = time.time(), 0
    with open(partial, "a", encoding="utf-8") as pf:
        for n, job in enumerate(send_order, 1):
            if job["id"] in done:
                continue
            row = rows[job["row"]]
            msgs, i = row["messages"], job["i"]
            m = msgs[i]
            expected = expected_call(m)
            sent = flatten_tool_calls(msgs[:i])                    # 앞 턴은 학습 때와 같은 글로
            body = {"model": args.model, "messages": sent, "temperature": 0, "max_tokens": args.max_tokens,
                    "stream": False, "tools": job["tools"]}
            t0 = time.time()
            resp = client.chat(body)
            sec = time.time() - t0
            try:
                message = resp["choices"][0]["message"]
            except (KeyError, IndexError, TypeError):
                sys.exit(f"[중단] 응답을 읽지 못했습니다: {json.dumps(resp, ensure_ascii=False)[:500]}")
            text, where = answer_text(message)
            prev_tool_turns = sum(1 for p in msgs[:i] if p.get("role") == "assistant" and p.get("tool_calls"))
            s = f9eval.score_turn(expected, text, refusal=(expected is None and prev_tool_turns == 0))
            usage, timings = resp.get("usage") or {}, resp.get("timings") or {}
            s.update({"id": job["id"], "turn": job["turn"],
                      "turn_type": "tool" if expected else ("refusal" if prev_tool_turns == 0 else "answer"),
                      "user": next((p["content"] for p in reversed(msgs[:i]) if p["role"] == "user"), ""),
                      "expected": expected or (m.get("content") or ""), "pred_text": text.strip(), "sec": round(sec, 2),
                      "template": (row.get("meta") or {}).get("template"),
                      "answer_from": where, "finish_reason": resp["choices"][0].get("finish_reason"),
                      "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                      "cached_tokens": timings.get("cache_n"),
                      "prompt_ms": timings.get("prompt_ms"), "predicted_ms": timings.get("predicted_ms")})
            if tok is not None:
                want = render_chat(tok, msgs[:i], job["tools"], add_generation_prompt=True)
                got = client.apply_template(sent, job["tools"])
                s["prompt_same"] = None if got is None else (got == want)
                n_tok = len(tok(want, add_special_tokens=False).input_ids)
                s["prompt_tokens_expected"] = n_tok
                s["prompt_tokens_same"] = None if usage.get("prompt_tokens") is None else (usage["prompt_tokens"] == n_tok)
            done[job["id"]] = s
            pf.write(json.dumps(s, ensure_ascii=False) + "\n")
            pf.flush()
            n_new += 1
            if n_new % 10 == 0 or n == len(send_order):
                rate = (time.time() - t_start) / n_new
                left = sum(1 for j in send_order if j["id"] not in done)
                print(f"  턴 {len(done)}/{len(jobs)} · 마지막 {sec:.1f}s · 평균 {rate:.1f}s/턴 · 남은 시간 약 {left * rate / 60:.0f}분", flush=True)

    results = [done[j["id"]] for j in jobs]                         # 파일 순서로 되돌린다
    lat = [r["sec"] for r in results]
    tool_t = [r for r in results if r["turn_type"] == "tool"]
    text_t = [r for r in results if r["turn_type"] != "tool"]
    ref_t = [r for r in results if r["turn_type"] == "refusal"]
    ans_t = [r for r in results if r["turn_type"] == "answer"]
    cold = [r["sec"] for r in results if not (r.get("cached_tokens") or 0) > 100]
    warm = [r["sec"] for r in results if (r.get("cached_tokens") or 0) > 100]
    summary = {
        "label": args.label, "base_url": args.base_url, "server": server, "request_model": args.model,
        "data": str(args.data).replace("\\", "/"), "data_sha256": data_sha,
        "n_rows": len(rows), "n_turns": len(results), "n_tool_turns": len(tool_t),
        "n_refusal_turns": len(ref_t), "n_answer_turns": len(ans_t),
        "n_exact_tool": sum(r["exact_ok"] for r in tool_t), "n_text_ok": sum(bool(r["text_ok"]) for r in text_t),
        "tool_name_acc": _pct(sum(r["name_ok"] for r in tool_t), len(tool_t)),
        "arg_exact_acc": _pct(sum(r["exact_ok"] for r in tool_t), len(tool_t)),
        "field_acc": _pct(sum(r["field_ok"] for r in tool_t), sum(r["field_total"] for r in tool_t)),
        "refusal_acc": _pct(sum(bool(r["text_ok"]) for r in ref_t), len(ref_t)),
        "text_turn_acc": _pct(sum(bool(r["text_ok"]) for r in text_t), len(text_t)),
        "turn_acc": _pct(sum(r["exact_ok"] for r in tool_t) + sum(bool(r["text_ok"]) for r in text_t), len(results)),
        "latency_mean_s": sum(lat) / len(lat) if lat else 0.0,
        "latency_p95_s": sorted(lat)[max(0, int(len(lat) * 0.95) - 1)] if lat else 0.0,
        "latency_first_seen_mean_s": sum(cold) / len(cold) if cold else None, "n_first_seen": len(cold),
        "latency_reused_mean_s": sum(warm) / len(warm) if warm else None, "n_reused": len(warm),
        "answer_from": {k: sum(1 for r in results if r.get("answer_from") == k) for k in ("tool_calls", "content")},
        "n_cut_by_max_tokens": sum(1 for r in results if r.get("finish_reason") == "length"),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if tok is not None:
        summary["prompt_check"] = {
            "tokenizer": str(args.tokenizer).replace("\\", "/"),
            "text_same": sum(1 for r in results if r.get("prompt_same") is True),
            "text_diff": sum(1 for r in results if r.get("prompt_same") is False),
            "text_unknown": sum(1 for r in results if r.get("prompt_same") is None),
            "tokens_same": sum(1 for r in results if r.get("prompt_tokens_same") is True),
            "tokens_diff": sum(1 for r in results if r.get("prompt_tokens_same") is False),
        }
    if args.gguf:
        g = Path(args.gguf)
        summary["gguf"] = {"file": g.name, "bytes": g.stat().st_size, "sha256": sha256_file(g)}

    per_tool: dict[str, dict] = {}
    for r in tool_t:
        d = per_tool.setdefault(r["expected_tool"], {"n": 0, "name_ok": 0, "exact_ok": 0, "f_ok": 0, "f_tot": 0})
        d["n"] += 1; d["name_ok"] += r["name_ok"]; d["exact_ok"] += r["exact_ok"]
        d["f_ok"] += r["field_ok"]; d["f_tot"] += r["field_total"]

    row_md = (f"| {args.label} | {summary['n_turns']} | {_f(summary['tool_name_acc'])} | {_f(summary['arg_exact_acc'])} | "
              f"{_f(summary['field_acc'])} | {_f(summary['refusal_acc'])} | {_f(summary['text_turn_acc'])} | "
              f"{_f(summary['turn_acc'])} | {summary['latency_mean_s']:.2f} |")
    n_ok = summary["n_exact_tool"] + summary["n_text_ok"]
    lines = [f"# F9 평가 (HTTP) — {args.label}", "",
             f"> 서버 `{args.base_url}` · llama.cpp `{server.get('build')}` · 모델 파일 `{server.get('model_path')}` ({server.get('ftype')})"
             f" · {summary['finished_at']} · 데이터 `{summary['data']}` ({len(rows)}행 · {len(results)}턴)", "",
             *HEADER, row_md, "",
             f"맞은 턴 {n_ok}/{len(results)}. 답을 읽은 곳: content {summary['answer_from']['content']}턴 · tool_calls {summary['answer_from']['tool_calls']}턴."
             f" max_tokens 에서 잘린 답 {summary['n_cut_by_max_tokens']}턴."]
    if tok is not None:
        pc = summary["prompt_check"]
        lines += ["", f"프롬프트 확인: 서버가 만든 글이 학습 때와 같음 {pc['text_same']}턴 · 다름 {pc['text_diff']}턴 · 확인 못 함 {pc['text_unknown']}턴"
                      f" / 입력 토큰 수 같음 {pc['tokens_same']}턴 · 다름 {pc['tokens_diff']}턴."]
    if cold or warm:
        lines += ["", "지연(이 PC · 채점 중 다른 작업이 같이 돌았으면 느리게 나온다): "
                      + (f"처음 보는 입력 {len(cold)}턴 평균 {summary['latency_first_seen_mean_s']:.1f}초" if cold else "")
                      + (" · " if cold and warm else "")
                      + (f"앞부분을 재사용한 {len(warm)}턴 평균 {summary['latency_reused_mean_s']:.1f}초" if warm else "") + "."]
    lines += ["", "## 턴 종류", "", "| 종류 | 턴 수 | 정확도 |", "| --- | ---: | ---: |",
              f"| 도구 호출 | {len(tool_t)} | 인자까지 {_f(summary['arg_exact_acc'])} |",
              f"| 거절·범위 밖 (첫 턴 텍스트) | {len(ref_t)} | {_f(summary['refusal_acc'])} |",
              f"| 도구 결과 뒤 답변 | {len(ans_t)} | {_f(_pct(sum(bool(r['text_ok']) for r in ans_t), len(ans_t)))} |", "",
              "## 도구별", "", "| 도구 | 종류 | 턴 n | 도구 선택 | 인자 일치 | 필드 정확도 |", "| --- | --- | ---: | ---: | ---: | ---: |"]
    for name, d in sorted(per_tool.items()):
        lines.append(f"| {name} | {kinds.get(name, '?')} | {d['n']} | {_f(_pct(d['name_ok'], d['n']))} | "
                     f"{_f(_pct(d['exact_ok'], d['n']))} | {_f(_pct(d['f_ok'], d['f_tot']))} |")
    missing = sorted(set(kinds) - set(per_tool))
    if missing:
        lines.append(f"| (평가셋에 없음) {', '.join(missing)} | — | — | — | — | — |")
    fails = [r for r in results if not (r["exact_ok"] or r["text_ok"])]
    lines += ["", f"## 실패 사례 (최대 10건 / 전체 실패 {len(fails)}턴)", ""]
    for r in fails[:10]:
        exp = json.dumps(r["expected"], ensure_ascii=False) if isinstance(r["expected"], dict) else str(r["expected"])
        pred_one = re.sub(r"\s+", " ", r["pred_text"])[:200]
        lines += [f"- **{r['id']}** `{r['template']}` [{r['turn_type']}] — 사용자: {r['user']}",
                  f"  - 기대: `{exp[:200]}`",
                  f"  - 예측: `{pred_one}`"]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps({"summary": summary, "per_tool": per_tool, "results": results},
                                                   ensure_ascii=False, indent=2), encoding="utf-8")
    safe = re.sub(r"[^\w가-힣]+", "_", args.label)
    (out.parent / f"summary_row_{safe}_{out.stem}.md").write_text(row_md + "\n", encoding="utf-8")
    partial.unlink(missing_ok=True)
    print("\n" + "\n".join(HEADER + [row_md]))
    print(f"\n맞은 턴 {n_ok}/{len(results)} · 저장 → {out} · {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
