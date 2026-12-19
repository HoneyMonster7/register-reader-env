#!/usr/bin/env bash
# Download the base checkpoint into HF_HOME on the pod (the image bakes no weights: ~19 GB).
#
#   bash /opt/app/fetch_model.sh                # Qwen/Qwen3.5-9B
#   bash /opt/app/fetch_model.sh Qwen/Qwen3.5-4B
#
# Whole repo, no --include filter: a filter is how chat_template.jinja or
# preprocessor_config.json goes missing, and neither absence raises -- prompts are just
# formatted wrong, or images resized with defaults.
set -euo pipefail
repo="${1:-Qwen/Qwen3.5-9B}"
: "${HF_HOME:?HF_HOME is unset -- run from an ssh session after start.sh, or export it}"
# /opt/hf is not in the image (no baked weights): without this, `df` fails under pipefail and the boot-time fetch
# writes /root/model.failed before downloading anything (first A100 pod, 2026-12-18).
mkdir -p "$HF_HOME"
df -h "$HF_HOME" | tail -1
time hf download "$repo"
snap=$(ls -d "$HF_HOME"/hub/models--${repo//\//--}/snapshots/* | tail -1)
python - "$snap" <<'PY'
import json, sys
from pathlib import Path
snap = Path(sys.argv[1])
cfg = json.loads((snap / "config.json").read_text())
assert cfg.get("model_type") == "qwen3_5", f"model_type {cfg.get('model_type')!r}"
for f in ("preprocessor_config.json", "tokenizer_config.json"):
    assert (snap / f).exists(), f"missing {f}"
gb = sum(p.stat().st_size for p in snap.glob("*.safetensors")) / 1e9
print(f"ok: {snap.name[:12]}  model_type=qwen3_5  {gb:.1f} GB safetensors")
PY
