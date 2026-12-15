#!/bin/bash
# Run in the isolated macOS deployment directory containing services/.
set -euo pipefail
umask 077
root="$PWD"
case "${1:-}" in
  build)
    mkdir -p bin
    for name in ui-broker proxy node-info workload-manager errors manual-nodes node-settings cluster-manager job-scheduler; do
      (cd "services/nvpair-$name" && go build -o "$root/bin/nvpair-$name" .)
    done
    (cd services/nvpair-model-router && CGO_ENABLED=1 go build -tags onnxrt -o "$root/bin/nvpair-estimator" ./cmd/nvpair-estimator)
    python3 "$(dirname "$0")/build_splash.py"
    ;;
  splash)
    exec /opt/homebrew/bin/splash serve \
      --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M \
      --model-dir "$HOME/Models/splash/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_M.gguf" \
      --draft-model "$HOME/Models/splash/Qwen3.8-27B-DFlash2" \
      --served-model-name qwen3.8-27b --language-only --offline \
      --host 127.0.0.1 --port 18081 --max-context 16384 --no-webui --idle-release off
    ;;
  broker)
    test -s config.json
    test -x bin/nvpair-ui-broker
    if pgrep -x nvpair-ui-broker >/dev/null; then
      echo "PAIR Broker already running" >&2
      exit 1
    fi
    curl -fsS --max-time 5 http://127.0.0.1:18081/v1/models >/dev/null
    export NVPAIR_ESTIMATES_URL=http://127.0.0.1:8261
    export NVPAIR_ESTIMATOR_CONFIG="$root/config.json"
    export NVPAIR_ESTIMATOR_MF_ROUTER_URL=http://127.0.0.1:18200
    export NVPAIR_PREFILL_URL=http://127.0.0.1:18202/estimate
    export NVPAIR_WAITING_URL=http://127.0.0.1:18202/waiting
    export NVPAIR_LOG_LEVEL=debug
    cd bin
    # Keep the broker's stdio transport open without sending any synthetic RPC.
    tail -f /dev/null | ./nvpair-ui-broker --log-level debug >> "$root/events.jsonl" 2>> "$root/broker.log"
    ;;
  *)
    echo "Usage: bash mac_pair.sh build|splash|broker" >&2
    exit 2
    ;;
esac
