#!/usr/bin/env bash
# GGUF 하나를 llama-server 에 올려 eval · real_dev 로 다시 채점한다 — 가이드 10장 3번 "재채점".
#
#   bash scripts/eval_gguf.sh f9-r1 Q4_K_M                 # outputs/f9-r1-gguf/f9-r1-Q4_K_M.gguf → outputs/f9-r1-gguf/Q4_K_M/
#   PORT=18082 THREADS=4 bash scripts/eval_gguf.sh f9-r1 Q5_K_M
#   DATASETS="real_dev" LIMIT=5 OUT_DIR=outputs/tmp bash scripts/eval_gguf.sh f9-r1 Q4_K_M     # 시험
#
# 결과: <OUT_DIR>/eval.md · eval_real_dev.md (+ .json) · server.log · run.log · .exit_code
#   real_test 는 여기서 채점하지 않는다 (가이드 9장 판정 규칙 2).
# 서버 옵션 가운데 답에 영향을 주는 것은 --reasoning off 하나다 — 프롬프트 끝에 빈 생각 블록이 붙어 학습 때와 같아진다.
#   앱이 llama-server 를 띄울 때도 같은 옵션이어야 한다. (-c · -t · --cache-ram 은 속도·메모리만 바꾼다)
# 그래픽카드는 쓰지 않는다. 끊기면 같은 명령을 다시 실행한다 — 한 턴부터 이어서 한다.
set -uo pipefail

RUN="${1:?run 이름 (예: f9-r1)}"
Q="${2:?양자화 이름 (예: Q4_K_M)}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
TAG="${LLAMA_TAG:-b12359}"
BIN="$ROOT/.cache/llama.cpp/bin-$TAG"
GGUF="${GGUF:-outputs/$RUN-gguf/$RUN-$Q.gguf}"
OUT="${OUT_DIR:-outputs/$RUN-gguf/$Q}"
PORT="${PORT:-18080}"
THREADS="${THREADS:-8}"
DATASETS="${DATASETS:-real_dev eval}"
TOKENIZER="${TOKENIZER:-outputs/$RUN-merged}"
LIMIT="${LIMIT:-0}"

PY="$ROOT/.venv/Scripts/python.exe"; [ -x "$PY" ] || PY="$ROOT/.venv/bin/python"
SERVER="$BIN/llama-server.exe"; [ -x "$SERVER" ] || SERVER="$BIN/llama-server"
[ -x "$SERVER" ] || { echo "[중단] llama-server 가 없습니다 ($BIN)"; exit 1; }
[ -f "$GGUF" ] || { echo "[중단] GGUF 가 없습니다 ($GGUF) — 먼저 scripts/make_gguf.sh"; exit 1; }
mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES="" PYTHONUTF8=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
rm -f "$OUT/.exit_code"
STOP="$OUT/.keep_awake.stop"; rm -f "$STOP"

SRV_PID=""
cleanup() {
  [ -n "$SRV_PID" ] && kill "$SRV_PID" 2> /dev/null
  touch "$STOP"
}
trap cleanup EXIT

if curl -s -m 2 "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; then
  echo "[중단] 포트 $PORT 를 이미 다른 서버가 쓰고 있습니다. PORT=<다른 번호> 로 실행하세요."; echo 1 > "$OUT/.exit_code"; exit 1
fi
"$PY" scripts/keep_awake.py "$STOP" 16 &
echo "== 서버 시작: $GGUF · 포트 $PORT · 스레드 $THREADS · $(date '+%F %T')" | tee -a "$OUT/run.log"
"$SERVER" -m "$GGUF" --host 127.0.0.1 --port "$PORT" -c 4096 -t "$THREADS" -np 1 --reasoning off --cache-ram 0 --no-webui \
  > "$OUT/server.log" 2>&1 &
SRV_PID=$!
for _ in $(seq 1 120); do
  curl -s -m 2 "http://127.0.0.1:$PORT/health" 2> /dev/null | grep -q '"ok"' && break
  kill -0 "$SRV_PID" 2> /dev/null || { echo "[중단] 서버가 뜨지 못했습니다 — $OUT/server.log"; tail -5 "$OUT/server.log"; echo 1 > "$OUT/.exit_code"; exit 1; }
  sleep 1
done
curl -s -m 2 "http://127.0.0.1:$PORT/health" | grep -q '"ok"' || { echo "[중단] 서버가 준비되지 않았습니다"; echo 1 > "$OUT/.exit_code"; exit 1; }

RC=0
for DS in $DATASETS; do
  DATA="data/f9/$DS.jsonl"
  [ -f "$DATA" ] || { echo "[중단] $DATA 가 없습니다"; RC=1; break; }
  NAME="eval_$DS"; [ "$DS" = "eval" ] && NAME="eval"
  echo "== 채점: $DS → $OUT/$NAME.md · $(date '+%F %T')" | tee -a "$OUT/run.log"
  "$PY" src/eval_http.py --base_url "http://127.0.0.1:$PORT/v1" --data "$DATA" --out "$OUT/$NAME.md" \
    --label "$RUN $Q" --tokenizer "$TOKENIZER" --gguf "$GGUF" --limit "$LIMIT" 2>&1 | tee -a "$OUT/run.log"
  rc=${PIPESTATUS[0]}
  [ "$rc" -ne 0 ] && { RC=$rc; break; }
done
echo "== 끝 (exit $RC) $(date '+%F %T')" | tee -a "$OUT/run.log"
echo "$RC" > "$OUT/.exit_code"
exit "$RC"
