#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LoRA 어댑터를 베이스 가중치에 합쳐 한 벌의 모델 폴더로 만든다 — 가이드 10장 1번 "병합".

  python scripts/merge_adapter.py --adapter outputs/f9-r1/adapter --out outputs/f9-r1-merged
  python scripts/merge_adapter.py --adapter outputs/f9-r1/adapter --out outputs/f9-r1-merged --verify 6   # 다시 계산해 맞는지만 본다

하는 일
  베이스(4비트로 줄이지 않은 원본 가중치)의 텐서를 하나씩 읽어, 어댑터가 붙는 텐서에만
      W' = W + (lora_alpha / r) · (B @ A)
  를 float32 로 계산해 더하고 float16 으로 저장한다. 나머지 텐서는 값 그대로 float16 으로 옮긴다.
  4비트(nf4)로 다시 줄이지 않는다 — 줄이는 일은 GGUF 변환 뒤 llama-quantize 가 한다.

왜 PEFT 의 merge_and_unload 를 쓰지 않나
  모델을 통째로 메모리에 올리면 8GB + 사본이 필요하다. 텐서 단위로 하면 1~2GB 로 끝나고 그래픽카드도 쓰지 않는다
  (학습·채점이 도는 중에도 돌릴 수 있다).

베이스는 이름을 직접 적지 않는다 — `--base`(폴더) 가 없으면 config.env 의 MODEL_ID 를 Hugging Face 캐시에서 찾는다(내려받지 않는다).
토크나이저·chat template 은 베이스 것을 그대로 복사한다. 어댑터 폴더의 chat template 이 베이스와 다르면 멈춘다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COPY_FILES = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
              "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json", "chat_template.jinja")
SHARD_BYTES = 1_200_000_000


def config_value(key: str) -> str:
    """config.env → config.local.env 순으로 읽은 값 (셸 변수 치환은 하지 않는다)."""
    val = ""
    for name in ("config.env", "config.local.env"):
        p = ROOT / name
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            m = re.match(rf"^\s*{re.escape(key)}\s*=\s*(.*?)\s*$", line)
            if m:
                val = m.group(1).strip().strip('"').strip("'")
    return val


def base_dir(arg: str) -> Path:
    if arg:
        p = Path(arg)
        if not p.is_dir():
            sys.exit(f"[중단] 베이스 폴더가 없습니다: {p}")
        return p
    model_id = config_value("MODEL_ID")
    if not model_id:
        sys.exit("[중단] config.env 에 MODEL_ID 가 없습니다. --base 로 폴더를 주세요.")
    from huggingface_hub import try_to_load_from_cache
    hit = try_to_load_from_cache(model_id, "model.safetensors.index.json")     # 캐시만 본다 — 내려받지 않는다
    if not isinstance(hit, str):
        sys.exit(f"[중단] {model_id} 의 가중치가 Hugging Face 캐시에 없습니다. 학습 환경에서 한 번 내려받은 뒤 다시 실행하세요.")
    return Path(hit).parent


def chat_template_of(folder: Path) -> str | None:
    p = folder / "chat_template.jinja"
    if p.exists():
        return p.read_text(encoding="utf-8")
    p = folder / "tokenizer_config.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8")).get("chat_template")
    return None


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lora_pairs(adapter_keys: list[str]) -> dict[str, tuple[str, str]]:
    """베이스 텐서 이름 → (lora_A 키, lora_B 키)."""
    out: dict[str, list[str | None]] = {}
    for k in adapter_keys:
        m = re.match(r"^(?:base_model\.model\.)?(.+)\.lora_([AB])(?:\.[^.]+)?\.weight$", k)
        if not m:
            sys.exit(f"[중단] 어댑터에 LoRA 가 아닌 텐서가 있습니다: {k} (modules_to_save 등은 이 스크립트가 다루지 않습니다)")
        slot = out.setdefault(m.group(1) + ".weight", [None, None])
        slot[0 if m.group(2) == "A" else 1] = k
    bad = [n for n, (a, b) in out.items() if a is None or b is None]
    if bad:
        sys.exit(f"[중단] A·B 짝이 맞지 않는 LoRA 텐서: {bad[:3]}")
    return {n: (a, b) for n, (a, b) in out.items()}  # type: ignore[misc]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, help="어댑터 폴더 (adapter_config.json · adapter_model.safetensors)")
    ap.add_argument("--out", required=True, help="합친 모델을 쓸 폴더")
    ap.add_argument("--base", default="", help="베이스 모델 폴더. 비우면 config.env 의 MODEL_ID 를 HF 캐시에서 찾는다")
    ap.add_argument("--verify", type=int, default=0, help="N>0 이면 합치지 않고, 이미 만든 --out 에서 텐서 N개를 다시 계산해 비교한다")
    args = ap.parse_args()

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    torch.set_grad_enabled(False)
    adapter, out = Path(args.adapter), Path(args.out)
    base = base_dir(args.base)
    cfg = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    for key, want in (("peft_type", "LORA"), ("use_dora", False), ("use_rslora", False), ("fan_in_fan_out", False)):
        if cfg.get(key) not in (want, None):
            sys.exit(f"[중단] 이 스크립트는 보통 LoRA 만 다룹니다 — adapter_config.json 의 {key}={cfg.get(key)!r}")
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern") or cfg.get("modules_to_save"):
        sys.exit("[중단] rank_pattern · alpha_pattern · modules_to_save 가 있는 어댑터는 다루지 않습니다")
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])

    t_base, t_ad = chat_template_of(base), chat_template_of(adapter)
    if t_ad is not None and t_base is not None and t_ad.strip() != t_base.strip():
        sys.exit("[중단] 어댑터 폴더의 chat template 이 베이스와 다릅니다 — 학습 때 쓴 템플릿을 확인하세요")

    index = json.loads((base / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    ad_file = adapter / "adapter_model.safetensors"
    with safe_open(str(ad_file), framework="pt") as fa:
        pairs = lora_pairs(list(fa.keys()))
        missing = [n for n in pairs if n not in index]
        if missing:
            sys.exit(f"[중단] 베이스에 없는 텐서를 가리키는 LoRA: {missing[:3]} (총 {len(missing)}개)")
        handles: dict[str, object] = {}

        def base_tensor(name: str):
            fn = index[name]
            if fn not in handles:
                handles[fn] = safe_open(str(base / fn), framework="pt")
            return handles[fn].get_tensor(name)

        inexact = {"tensors": 0, "max_abs_diff": 0.0}       # LoRA 대상이 아닌 텐서가 float16 으로 옮기며 달라진 정도

        def merged(name: str):
            w = base_tensor(name)
            if name not in pairs:
                m = w.to(torch.float16)
                if not torch.isfinite(m).all():
                    sys.exit(f"[중단] float16 으로 옮기니 inf/nan 이 생겼습니다: {name}")
                diff = float((m.to(torch.float32) - w.to(torch.float32)).abs().max()) if w.numel() else 0.0
                if diff > 0:
                    inexact["tensors"] += 1
                    inexact["max_abs_diff"] = max(inexact["max_abs_diff"], diff)
                return m, None
            a, b = fa.get_tensor(pairs[name][0]).to(torch.float32), fa.get_tensor(pairs[name][1]).to(torch.float32)
            delta = scale * (b @ a)
            if delta.shape != w.shape:
                sys.exit(f"[중단] 모양이 다릅니다: {name} {tuple(w.shape)} ≠ {tuple(delta.shape)}")
            m = (w.to(torch.float32) + delta).to(torch.float16)
            if not torch.isfinite(m).all():
                sys.exit(f"[중단] 합친 값에 inf/nan 이 있습니다: {name}")
            return m, float(delta.abs().mean() / w.to(torch.float32).abs().mean().clamp_min(1e-12))

        names = list(index.keys())

        if args.verify:
            out_index = json.loads((out / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
            if set(out_index) != set(names):
                sys.exit("[틀림] 합친 폴더의 텐서 목록이 베이스와 다릅니다")
            picks = [n for n in names if n in pairs]
            step = max(1, len(picks) // args.verify)
            picks = picks[::step][:args.verify] + [n for n in names if n not in pairs][:2]
            bad = 0
            for n in picks:
                want, _ = merged(n)
                with safe_open(str(out / out_index[n]), framework="pt") as fo:
                    got = fo.get_tensor(n)
                same = got.dtype == want.dtype and torch.equal(got, want)
                changed = (n in pairs) and not torch.equal(got, base_tensor(n).to(torch.float16))
                print(f"  {'같음' if same else '다름'} · {'LoRA 반영됨' if changed else ('LoRA 대상 아님' if n not in pairs else 'LoRA 반영 안 됨!')} · {n}")
                bad += (not same) or ((n in pairs) and not changed)
            print(f"검산 {len(picks)}개 중 {len(picks) - bad}개 통과")
            sys.exit(1 if bad else 0)

        if out.exists() and any(out.iterdir()):
            sys.exit(f"[중단] {out} 이 비어 있지 않습니다. 다른 폴더를 주거나 먼저 비우세요.")
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        shard: dict[str, object] = {}
        shard_bytes, shards, n_merged, ratios = 0, [], 0, []

        def flush() -> None:
            nonlocal shard, shard_bytes
            if not shard:
                return
            tmp = out / f"_shard_{len(shards):05d}.safetensors"
            save_file(shard, str(tmp), metadata={"format": "pt"})
            shards.append((tmp, list(shard.keys())))
            shard, shard_bytes = {}, 0

        for i, n in enumerate(names, 1):
            m, ratio = merged(n)
            if ratio is not None:
                n_merged += 1
                ratios.append(ratio)
            shard[n] = m
            shard_bytes += m.numel() * 2
            if shard_bytes >= SHARD_BYTES:
                flush()
            if i % 50 == 0 or i == len(names):
                print(f"  {i}/{len(names)} 텐서 · 합친 것 {n_merged} · {time.time() - t0:.0f}초", flush=True)
        flush()
        for h in handles.values():
            h.__exit__(None, None, None)

    if n_merged != len(pairs):
        sys.exit(f"[중단] LoRA 짝 {len(pairs)}개 중 {n_merged}개만 합쳐졌습니다")
    weight_map = {}
    for k, (tmp, keys) in enumerate(shards, 1):
        final = out / f"model-{k:05d}-of-{len(shards):05d}.safetensors"
        tmp.rename(final)
        weight_map.update({key: final.name for key in keys})
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"format": "pt"}, "weight_map": weight_map}, indent=2), encoding="utf-8")
    for fn in COPY_FILES:
        if (base / fn).exists():
            shutil.copyfile(base / fn, out / fn)
    conf = json.loads((out / "config.json").read_text(encoding="utf-8"))
    for key in ("torch_dtype", "dtype"):
        if key in conf:
            conf[key] = "float16"
    (out / "config.json").write_text(json.dumps(conf, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ratios.sort()
    info = {
        "base": base.name, "base_model_id": cfg.get("base_model_name_or_path"),
        "adapter": str(adapter).replace("\\", "/"), "adapter_sha256": sha256_file(ad_file),
        "lora_r": cfg["r"], "lora_alpha": cfg["lora_alpha"], "scale": scale,
        "merged_tensors": n_merged, "total_tensors": len(names), "merged_dtype": "float16",
        "delta_over_weight_mean_abs": {"min": ratios[0], "median": ratios[len(ratios) // 2], "max": ratios[-1]},
        "untouched_tensors_changed_by_float16": inexact,
        "method": "W + scale * (B @ A) in float32, streamed per tensor",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "elapsed_s": round(time.time() - t0, 1),
    }
    (out / "MERGE_INFO.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"끝 → {out} · 텐서 {len(names)}개 중 {n_merged}개에 어댑터를 더함 · 조각 {len(shards)}개 · {info['elapsed_s']}초")


if __name__ == "__main__":
    main()
