#!/usr/bin/env bash
# 합친 모델 폴더 → GGUF(f16) → 양자화 파일들 — 가이드 10장 2번 "변환".
#
#   bash scripts/make_gguf.sh f9-r1                       # outputs/f9-r1-merged → outputs/f9-r1-gguf/f9-r1-{f16,Q8_0,Q5_K_M,Q4_K_M}.gguf
#   QUANTS="Q4_K_M" bash scripts/make_gguf.sh f9-r1       # 일부만
#
# 필요한 것 (저장소 안, git 이 무시하는 .cache/llama.cpp/ — LLAMA_TAG 로 버전을 바꾼다)
#   bin-<tag>/llama-quantize(.exe)             llama.cpp 공식 빌드
#   src-<tag>/convert_hf_to_gguf.py · gguf-py  같은 버전의 소스
#   pydeps/                                    변환 스크립트가 요구하는 sentencepiece (학습용 .venv 에는 넣지 않는다)
# 그래픽카드는 쓰지 않는다. 이미 있는 파일은 다시 만들지 않는다(지우고 다시 실행하면 새로 만든다).
set -euo pipefail

RUN="${1:?run 이름을 주세요 (예: f9-r1)}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
TAG="${LLAMA_TAG:-b12359}"
LC="$ROOT/.cache/llama.cpp"
BIN="$LC/bin-$TAG"
SRC="$LC/src-$TAG"
MERGED="${MERGED_DIR:-outputs/$RUN-merged}"
OUT="${GGUF_DIR:-outputs/$RUN-gguf}"
QUANTS="${QUANTS:-Q8_0 Q5_K_M Q4_K_M}"
THREADS="${THREADS:-8}"

PY="$ROOT/.venv/Scripts/python.exe"; [ -x "$PY" ] || PY="$ROOT/.venv/bin/python"
QUANTIZE="$BIN/llama-quantize.exe"; [ -x "$QUANTIZE" ] || QUANTIZE="$BIN/llama-quantize"
[ -x "$PY" ] || { echo "[중단] venv 가 없습니다 ($ROOT/.venv)"; exit 1; }
[ -x "$QUANTIZE" ] || { echo "[중단] llama-quantize 가 없습니다 ($BIN)"; exit 1; }
[ -f "$SRC/convert_hf_to_gguf.py" ] || { echo "[중단] convert_hf_to_gguf.py 가 없습니다 ($SRC)"; exit 1; }
[ -f "$MERGED/model.safetensors.index.json" ] || { echo "[중단] 합친 모델이 없습니다 ($MERGED) — 먼저 scripts/merge_adapter.py"; exit 1; }
mkdir -p "$OUT"

export CUDA_VISIBLE_DEVICES="" PYTHONUTF8=1 HF_HUB_OFFLINE=1
# Windows 의 python 은 PYTHONPATH 를 Windows 경로로 받아야 한다 (Git Bash 가 바꿔 주지 않는 경우가 있다)
if command -v cygpath > /dev/null 2>&1; then PYDEPS="$(cygpath -w "$LC/pydeps")"; else PYDEPS="$LC/pydeps"; fi
export PYTHONPATH="$PYDEPS"

# GGUF 안에 적을 이름·출처 — 합칠 때 남긴 MERGE_INFO.json 에서 만든다 (베이스 이름을 이 파일에 직접 적지 않는다)
META="$OUT/gguf_metadata.json"
"$PY" - "$MERGED/MERGE_INFO.json" "$META" "$RUN" "${GGUF_LICENSE:-}" <<'PYEOF'
import json, sys
info_path, out_path, run, lic = sys.argv[1:5]
try:
    info = json.load(open(info_path, encoding="utf-8"))
except OSError:
    info = {}
meta = {"general.name": run,
        "general.description": "유니버스(Univ-Us · WE-Meet) F9 자연어 대화용 — 일정 도구 11개를 고르고 인자를 채우도록 미세조정한 모델 (LoRA 를 베이스에 합침)",
        "general.languages": ["ko"], "general.tags": ["function-calling", "korean", "lora-merged"]}
base = info.get("base_model_id")
if base:
    meta["general.base_models"] = [{"name": base.split("/")[-1], "organization": base.split("/")[0],
                                    "repo_url": f"https://huggingface.co/{base}"}]
if lic:
    meta["general.license"] = lic
json.dump(meta, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
PYEOF

F16="$OUT/$RUN-f16.gguf"
if [ ! -f "$F16" ]; then
  echo "== 변환: $MERGED → $F16"
  "$PY" "$SRC/convert_hf_to_gguf.py" "$MERGED" --outfile "$F16.part" --outtype f16 --metadata "$META" > "$OUT/convert.log" 2>&1 \
    || { echo "[실패] 변환 — $OUT/convert.log 의 끝을 보세요"; tail -5 "$OUT/convert.log"; exit 1; }
  mv "$F16.part" "$F16"
else
  echo "== 변환: 이미 있음 ($F16)"
fi

for Q in $QUANTS; do
  DST="$OUT/$RUN-$Q.gguf"
  if [ -f "$DST" ]; then echo "== 양자화 $Q: 이미 있음"; continue; fi
  echo "== 양자화 $Q"
  "$QUANTIZE" "$F16" "$DST.part" "$Q" "$THREADS" > "$OUT/quantize_$Q.log" 2>&1 \
    || { echo "[실패] 양자화 $Q — $OUT/quantize_$Q.log 의 끝을 보세요"; tail -5 "$OUT/quantize_$Q.log"; exit 1; }
  mv "$DST.part" "$DST"
done

echo "== 지문"
( cd "$OUT" && sha256sum "$RUN"-*.gguf | tee SHA256SUMS && ls -l "$RUN"-*.gguf | awk '{printf "%14d  %s\n", $5, $9}' )
echo "끝 → $OUT"
