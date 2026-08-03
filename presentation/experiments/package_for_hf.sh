#!/usr/bin/env bash
# Bundle regen caches for Hugging Face. Run from presentation/experiments/.
set -euo pipefail
cd "$(dirname "$0")"

OUT="whowhen-regen-artifacts.tar.gz"
DIRS=(
  ablation_outputs
  ablation_outputs_api
  ablation_outputs_pilot_diverse
  corrective_pilot
  hybrid_eval
  top3_rerank_pilot
)

missing=()
for d in "${DIRS[@]}"; do
  [[ -d "$d" ]] || missing+=("$d")
done
if ((${#missing[@]})); then
  echo "Missing folders (checkout thesis/experiments-locked or regenerate):" >&2
  printf '  %s\n' "${missing[@]}" >&2
  exit 1
fi

tar -czvf "$OUT" "${DIRS[@]}"
echo "Created $OUT ($(du -h "$OUT" | cut -f1))"
