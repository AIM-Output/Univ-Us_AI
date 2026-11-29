#!/usr/bin/env bash
# GGUF 를 Hugging Face 모델 저장소에 올린다 — 가이드 10장 4번 "올리기". (GitHub Release 는 파일당 2GiB 까지라 못 올린다)
#
#   bash scripts/hf_upload.sh f9-r1 <HF 저장소 id> Q4_K_M           # 무엇을 올릴지만 보여 준다 (아무것도 올리지 않는다)
#   bash scripts/hf_upload.sh f9-r1 <HF 저장소 id> Q4_K_M --go      # 실제로 올린다
#   예) <HF 저장소 id> = 내계정/univus-f9-gguf  또는  조직이름/univus-f9-gguf
#
# 먼저 할 일 (한 번): Hugging Face 계정으로 로그인 — 토큰은 본인이 직접 넣는다(쓰기 권한 토큰).
#   .venv/Scripts/hf.exe auth login          # 맥·리눅스: .venv/bin/hf auth login
#
# 하는 일 (--go)
#   1. 모델 카드 · SHA256SUMS 를 결과 파일에서 다시 만든다 (scripts/hf_card.py → outputs/<run>-gguf/hf/)
#   2. 저장소가 없으면 **공개**로 만든다 — 앱이 토큰 없이 내려받아야 하므로 공개여야 한다
#   3. README.md · SHA256SUMS · GGUF 파일을 올린다 (끊기면 같은 명령을 다시 실행)
#   4. 올라간 커밋을 읽어, 앱의 local_llm.json 에 넣을 값(url · bytes · sha256)을 찍는다
#      주소는 커밋에 고정한다(…/resolve/<커밋>/<파일>) — 나중에 저장소의 파일을 바꿔도 앱이 받는 파일은 그대로다.
# 토큰은 이 스크립트가 다루지 않는다(로그인 정보는 hf 가 사용자 폴더에 둔다). 비밀값을 커밋하지 않는다.
set -euo pipefail

RUN="${1:?run 이름 (예: f9-r1)}"
REPO="${2:?Hugging Face 저장소 id (예: 내계정/univus-f9-gguf)}"
shift 2
GO=0; QUANTS=()
for a in "$@"; do
  if [ "$a" = "--go" ]; then GO=1; else QUANTS+=("$a"); fi
done
[ "${#QUANTS[@]}" -gt 0 ] || { echo "[중단] 올릴 양자화를 적으세요 (예: Q4_K_M)"; exit 1; }

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONUTF8=1
PY="$ROOT/.venv/Scripts/python.exe"; [ -x "$PY" ] || PY="$ROOT/.venv/bin/python"
HF="$ROOT/.venv/Scripts/hf.exe"; [ -x "$HF" ] || HF="$ROOT/.venv/bin/hf"
[ -x "$HF" ] || { echo "[중단] hf 명령이 없습니다 ($ROOT/.venv) — requirements 를 설치한 venv 가 필요합니다"; exit 1; }
D="outputs/$RUN-gguf"

"$PY" scripts/hf_card.py "$RUN" "${QUANTS[@]}"
echo
echo "== 올릴 곳: https://huggingface.co/$REPO (모델 저장소 · 공개)"
echo "== 올릴 파일:"
echo "   $D/hf/README.md        → README.md   (모델 카드)"
echo "   $D/hf/SHA256SUMS       → SHA256SUMS"
for Q in "${QUANTS[@]}"; do
  F="$D/$RUN-$Q.gguf"
  echo "   $F → $RUN-$Q.gguf   ($(du -h "$F" | cut -f1))"
done

if [ "$GO" -ne 1 ]; then
  echo
  echo "아직 아무것도 올리지 않았습니다. 모델 카드($D/hf/README.md)를 읽어 본 뒤, 올리려면 같은 명령 끝에 --go 를 붙이세요."
  exit 0
fi

"$HF" auth whoami > /dev/null 2>&1 || { echo "[중단] 로그인이 안 돼 있습니다. 먼저:  $HF auth login"; exit 1; }
echo "== 로그인 계정: $("$HF" auth whoami 2> /dev/null | head -1)"
"$HF" repos create "$REPO" --repo-type model --public --exist-ok
"$HF" upload "$REPO" "$D/hf/README.md" README.md --commit-message "모델 카드 ($RUN)"
"$HF" upload "$REPO" "$D/hf/SHA256SUMS" SHA256SUMS --commit-message "SHA256SUMS ($RUN)"
for Q in "${QUANTS[@]}"; do
  "$HF" upload "$REPO" "$D/$RUN-$Q.gguf" "$RUN-$Q.gguf" --commit-message "$RUN $Q"
done

echo
echo "== 올라간 것 확인 · 앱 설정값"
"$PY" - "$REPO" "$D/hf/files.json" << 'PYEOF'
import json, sys, urllib.request
from huggingface_hub import HfApi
repo, files_json = sys.argv[1], sys.argv[2]
info = HfApi().model_info(repo, files_metadata=True)
print(f"저장소 {repo} · 커밋 {info.sha} · {'비공개' if info.private else '공개'}")
if info.private:
    print("[주의] 비공개 저장소입니다 — 앱은 토큰 없이 내려받으므로 공개로 바꿔야 합니다 (저장소 Settings → Change visibility).")
remote = {s.rfilename: s for s in info.siblings}
for f in json.load(open(files_json, encoding="utf-8"))["files"]:
    s = remote.get(f["name"])
    url = f"https://huggingface.co/{repo}/resolve/{info.sha}/{f['name']}"
    ok_size = s is not None and s.size == f["bytes"]
    ok_sha = s is not None and getattr(s, "lfs", None) is not None and s.lfs.sha256 == f["sha256"]
    print(f"\n{f['name']}: 크기 {'같음' if ok_size else '다름!'} · sha256 {'같음' if ok_sha else '확인 못 함/다름!'}")
    print("  앱(F9_Chat_agent/chat/local_llm.json)의 model 에 넣을 값:")
    print(json.dumps({"name": f["name"][:-5], "file": f["name"], "url": url, "bytes": f["bytes"], "sha256": f["sha256"]}, ensure_ascii=False, indent=4))
PYEOF
