# bottlenet

Inference engine for Inkling-2-Mini on Apple Silicon (Metal).

## Setup (macOS)

1. Install prerequisites:
   - Xcode Command Line Tools (`xcode-select --install`)
   - Go 1.22+ and ggml (`brew install go ggml`)

2. Download the model, tokenizer, and config:
   ```bash
   ./download_model.sh
   ```

3. Build and start the OpenAI-compatible server:
   ```bash
   SERVE=:8080 CONTEXT=200000 THINK=0 ./start.sh
   ```
   Endpoint: `http://localhost:8080/v1`
