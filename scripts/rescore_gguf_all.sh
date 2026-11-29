#!/usr/bin/env bash
# 양자화한 GGUF 여러 개를 한꺼번에(서버 하나씩, 나란히) 다시 채점한다 — 가이드 10장 3번. 따로 뜬 Git Bash 창에서 돌린다.
#
#   bash scripts/rescore_gguf_all.sh f9-r1                      # Q8_0 · Q5_K_M · Q4_K_M 를 eval · real_dev 로
#   QUANTS="Q4_K_M" THREADS=8 bash scripts/rescore_gguf_all.sh f9-r1
#
# 창을 따로 띄우려면 (PowerShell):
#   Start-Process "C:\Program Files\Git\bin\bash.exe" -ArgumentList "--login","<이 스크립트를 부르는 .sh 파일의 경로>"
#   (명령을 -c 로 넘기면 따옴표가 깨져 실행되지 않는다 — 두 줄짜리 .sh 파일을 만들어 그 경로를 준다)
#
# 결과: outputs/<run>-gguf/<양자화>/ (scripts/eval_gguf.sh 참고) · 진행 로그 outputs/<run>-gguf/rescore_<양자화>.out
#       전부 끝나면 outputs/<run>-gguf/.rescore_exit_code. 끊기면 같은 명령을 다시 실행한다(이어서 한다).
# CPU 를 나눠 쓰므로 결과의 "지연"은 실제보다 느리게 적힌다. 정확도에는 영향이 없다.
set -uo pipefail
RUN="${1:?run 이름 (예: f9-r1)}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
QUANTS="${QUANTS:-Q4_K_M Q5_K_M Q8_0}"
THREADS="${THREADS:-4}"
BASE_PORT="${BASE_PORT:-18081}"
D="outputs/$RUN-gguf"
mkdir -p "$D"
rm -f "$D/.rescore_exit_code"
date '+%F %T' > "$D/.rescore_started"
printf '\033]0;%s\007' "$RUN GGUF 재채점 (running)"
echo "== $RUN GGUF 재채점 시작 $(date '+%F %T') · $QUANTS · 서버마다 스레드 $THREADS"
echo "   진행: tail -f $D/rescore_<양자화>.out"

pids=(); names=(); n=0
for Q in $QUANTS; do
  PORT=$((BASE_PORT + n)) THREADS="$THREADS" bash scripts/eval_gguf.sh "$RUN" "$Q" > "$D/rescore_$Q.out" 2>&1 &
  pids+=($!); names+=("$Q"); n=$((n + 1))
done
RC=0
for i in "${!pids[@]}"; do
  wait "${pids[$i]}"; rc=$?
  echo "   ${names[$i]} 끝 (exit $rc) $(date '+%F %T')"
  [ "$rc" -ne 0 ] && RC=$rc
done
echo "$RC" > "$D/.rescore_exit_code"
printf '\033]0;%s\007' "$RUN GGUF 재채점 (done)"
echo "== 전부 끝 (exit $RC) $(date '+%F %T')"
