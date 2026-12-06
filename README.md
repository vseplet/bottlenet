# bottlenet

Inference engine for Inkling-2-Mini on Apple Silicon (Metal).

## Setup (macOS)

1. Install prerequisites:
   - Xcode Command Line Tools (`xcode-select --install`)
   - Go 1.22+ (`brew install go`)

2. Download the GGUF model and tokenizer/config into `models/`:
   - `models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ2_XXS.gguf`
   - `models/Inkling-2-Mini/tokenizer.json`
   - `models/Inkling-2-Mini/config.json`

3. Build and start the OpenAI-compatible server:
   ```bash
   SERVE=:8080 CONTEXT=200000 THINK=0 ./start.sh
   ```
   Endpoint: `http://localhost:8080/v1`
