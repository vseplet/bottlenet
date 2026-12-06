#!/bin/bash
set -e -o pipefail
cd "$(dirname "$0")"
D="${MODEL:-models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ2_XXS.gguf}"
N="${N:-8192}"
CGO_ENABLED=1 go build -o bottlenet-inkling2 ./cmd/inkling2
stty sane 2>/dev/null || true
if [ -n "${SERVE:-}" ]; then
  exec ./bottlenet-inkling2 -serve "$SERVE" -model "$D" -n "$N" -context "${CONTEXT:-200000}" -budget-gib "${BUDGET_GIB:-12.8}" -think "${THINK:-${BN_THINK:-0}}"
fi
exec ./bottlenet-inkling2 -chat -model "$D" -n "$N" -context "${CONTEXT:-200000}" -budget-gib "${BUDGET_GIB:-12.8}" -think "${THINK:-${BN_THINK:-0}}"
