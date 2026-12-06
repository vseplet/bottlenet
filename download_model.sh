#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

GGUF_DIR="models/Inkling-2-Mini-GGUF"
BASE_DIR="models/Inkling-2-Mini"
GGUF_FILE="$GGUF_DIR/Inkling-2-Mini-UD-IQ2_XXS.gguf"

mkdir -p "$GGUF_DIR" "$BASE_DIR"

echo "Downloading tokenizer.json and config.json from thinkingmachines/Inkling-2-Mini..."
curl -fL -C - -o "$BASE_DIR/tokenizer.json" \
  "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/tokenizer.json"
curl -fL -C - -o "$BASE_DIR/config.json" \
  "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/config.json"

echo "Downloading Inkling-2-Mini-UD-IQ2_XXS.gguf from unsloth/Inkling-2-Mini-GGUF..."
curl -fL -C - -o "$GGUF_FILE" \
  "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-IQ2_XXS.gguf"

echo "Done. Start server with:"
echo "  SERVE=:8080 CONTEXT=200000 THINK=0 ./start.sh"
