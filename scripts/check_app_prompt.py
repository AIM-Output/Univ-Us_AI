#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""앱(WE-Meet F9_Chat_agent)이 모델에 보내는 것이 학습 데이터와 같은지 본다 — 가이드 10장 6번 "꼭 확인".

  python scripts/check_app_prompt.py <F9_Chat_agent/chat 폴더>
  python scripts/check_app_prompt.py <F9_Chat_agent/chat 폴더> --server http://127.0.0.1:18080 --tokenizer outputs/f9-r1-merged
  # 예) 패치 브랜치에서 꺼내 보기:
  #   git show origin/wemeet/f9-chat-integration:F9_Chat_agent/chat/config.py  > /tmp/chat/config.py
  #   git show origin/wemeet/f9-chat-integration:F9_Chat_agent/chat/tools.json > /tmp/chat/tools.json
  #   python scripts/check_app_prompt.py /tmp/chat

한 글자라도 다르면 정확도가 떨어진다. 비교하는 것:
  1. system 문구 — 앱 `config.py` 의 WEEKDAY_KO · SYSTEM_RULES 로 만든 글 ↔ 생성기 `prepare_f9.system_message(now)`
     (요일 7개 · 자정 직후 · 한 자리 월·일을 포함한 여러 시각으로 비교)
  2. 도구 정의 — 앱 `tools.json` ↔ `tools/f9_tools.json`
  3. (`--server` 를 줄 때) 프롬프트 전체 — 앱이 보내는 요청(`llm.wire_messages` 로 편 messages + 앱의 tools)으로
     llama-server 가 만든 글(`POST /apply-template`) ↔ 학습·평가 때의 글(`common.render_chat`).
     `--data`(기본 data/f9/eval.jsonl)의 모든 assistant 턴으로 본다 — 수정·삭제의 두 번째 호출(앞 턴 + 도구 결과)까지.
     서버는 앱과 같은 옵션(`--reasoning off`)으로 떠 있어야 한다. 모델에 묻지 않으므로 빠르다(턴마다 몇 ms).
앱의 system 글을 만드는 식(`service.system_prompt`)은 "오늘은 {날짜}({요일}) {시:분} 입니다. 주 시작은 월요일입니다.\\n{SYSTEM_RULES}" 로
가정한다 — 앱 코드가 바뀌면 이 파일의 APP_FORMAT 도 같이 고친다.
1·2 는 앱 코드를 실행하지 않는다(config.py 의 상수만 읽는다). 3 은 앱의 `chat.llm` · `chat.tools` 를 불러 쓴다(표준 라이브러리만 쓰는 모듈).
다르면 종료 코드 1. 1·2 는 표준 라이브러리만, 3 은 transformers 의 토크나이저를 읽는다.
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import json
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import prepare_f9  # noqa: E402

APP_FORMAT = "오늘은 {now:%Y-%m-%d}({wd}) {now:%H:%M} 입니다. 주 시작은 월요일입니다.\n{rules}"
NOWS = [dt.datetime(2026, 11, 23 + i, 9 + i, 5 * i) for i in range(7)] + [dt.datetime(2027, 1, 1, 0, 0), dt.datetime(2027, 3, 9, 23, 55)]


def constants(path: Path) -> dict:
    """config.py 를 실행하지 않고 맨 위의 상수 대입만 읽는다."""
    out = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                pass
    return out


def check_server(chat: Path, server: str, tokenizer: str, data: Path) -> int:
    """3. 앱이 보내는 요청으로 서버가 만든 프롬프트 ↔ 학습 때의 프롬프트. 다른 턴 수를 돌려준다."""
    from common import load_jsonl, render_chat
    from transformers import AutoTokenizer

    os.environ.setdefault("F9_DATA_DIR", tempfile.mkdtemp(prefix="f9check_"))     # 앱의 data/ 를 건드리지 않게
    sys.path.insert(0, str(chat.parent))
    from chat import llm as app_llm          # noqa: E402 — 앱 코드 (F9_Chat_agent/chat)
    from chat import tools as app_tools      # noqa: E402

    tok = AutoTokenizer.from_pretrained(tokenizer)
    app_tool_list, _ = app_tools.load()
    rows = load_jsonl(data)
    n = diff = 0
    first = None
    for row in rows:
        msgs = row["messages"]
        for i, m in enumerate(msgs):
            if m.get("role") != "assistant":
                continue
            n += 1
            want = render_chat(tok, msgs[:i], row["tools"], add_generation_prompt=True)
            body = {"messages": app_llm.wire_messages(msgs[:i]), "tools": app_tool_list}
            req = urllib.request.Request(server.rstrip("/") + "/apply-template", data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                         headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=60) as r:
                got = json.loads(r.read().decode("utf-8")).get("prompt")
            if got != want:
                diff += 1
                if first is None:
                    k = next((j for j, (a, b) in enumerate(zip(got or "", want)) if a != b), min(len(got or ""), len(want)))
                    first = (row.get("id"), k, (got or "")[max(0, k - 40):k + 60], want[max(0, k - 40):k + 60])
    print(f"3. 프롬프트 전체: {'같음' if not diff else '다름'} ({data.name} 의 {n}턴 중 {n - diff}턴 일치 — 두 번째 호출 "
          f"{sum(1 for r in rows if sum(1 for m in r['messages'] if m.get('role') == 'assistant') > 1)}행 포함)")
    if first:
        print(f"   처음 다른 곳: {first[0]} 의 {first[1]}번째 글자")
        print("   서버(앱 요청):", repr(first[2]))
        print("   학습 때      :", repr(first[3]))
    return diff


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("chat", help="앱의 F9_Chat_agent/chat 폴더")
    ap.add_argument("--server", default="", help="떠 있는 llama-server 주소 (예: http://127.0.0.1:18080) — 주면 3번 비교까지 한다")
    ap.add_argument("--tokenizer", default="", help="합친 모델 폴더 (3번 비교에 필요. 예: outputs/f9-r1-merged)")
    ap.add_argument("--data", default=str(ROOT / "data" / "f9" / "eval.jsonl"), help="3번 비교에 쓸 행")
    args = ap.parse_args()
    chat = Path(args.chat)
    bad = 0
    c = constants(chat / "config.py")
    if "SYSTEM_RULES" not in c or "WEEKDAY_KO" not in c:
        print("config.py 에서 SYSTEM_RULES · WEEKDAY_KO 를 찾지 못했습니다 — 앱 코드가 바뀌었는지 확인하세요")
        return 1
    diff = 0
    for now in NOWS:
        app = APP_FORMAT.format(now=now, wd=c["WEEKDAY_KO"][now.weekday()], rules=c["SYSTEM_RULES"])
        gen = prepare_f9.system_message(now)
        gen = gen["content"] if isinstance(gen, dict) else gen
        if app != gen:
            diff += 1
            if diff == 1:
                i = next((k for k, (a, b) in enumerate(zip(app, gen)) if a != b), min(len(app), len(gen)))
                print(f"system 문구가 다릅니다 (기준시각 {now:%Y-%m-%d %H:%M}) — {i}번째 글자부터")
                print("   앱    :", repr(app[max(0, i - 30):i + 40]))
                print("   생성기:", repr(gen[max(0, i - 30):i + 40]))
    print(f"1. system 문구: {'같음' if not diff else '다름'} (기준시각 {len(NOWS)}개 중 {len(NOWS) - diff}개 일치)")
    bad += bool(diff)

    a = json.loads((chat / "tools.json").read_text(encoding="utf-8"))
    b = json.loads((ROOT / "tools" / "f9_tools.json").read_text(encoding="utf-8"))
    print(f"2. 도구 정의: {'같음' if a == b else '다름'}")
    if a != b:
        bad += 1
        la = a.get("tools", a) if isinstance(a, dict) else a
        lb = b.get("tools", b) if isinstance(b, dict) else b
        if isinstance(la, list) and isinstance(lb, list):
            na = {t["function"]["name"]: t for t in la if isinstance(t, dict) and "function" in t}
            nb = {t["function"]["name"]: t for t in lb if isinstance(t, dict) and "function" in t}
            for k in sorted(set(na) | set(nb)):
                if na.get(k) != nb.get(k):
                    print("   다른 도구:", k, "(앱에만 있음)" if k not in nb else "(저장소에만 있음)" if k not in na else "")

    if args.server:
        if not args.tokenizer:
            print("3. 프롬프트 전체: --tokenizer <합친 모델 폴더> 가 필요합니다")
            return 1
        bad += bool(check_server(chat, args.server, args.tokenizer, Path(args.data)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
