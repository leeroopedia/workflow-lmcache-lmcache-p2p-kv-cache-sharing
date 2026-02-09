#!/usr/bin/env bash
# Launch a vLLM instance with LMCache P2P KV cache sharing enabled.
#
# Usage:
#   ./scripts/launch_vllm_instance.sh 1    # Launch instance 1 on GPU 0
#   ./scripts/launch_vllm_instance.sh 2    # Launch instance 2 on GPU 1
#
# Prerequisites:
#   - vLLM >= 0.7.0 installed
#   - LMCache >= 0.2.0 installed
#   - NIXL installed (https://github.com/ai-dynamo/nixl)
#   - At least 2 GPUs available
#   - LMCache controller running (see launch_controller.py)

set -euo pipefail

INSTANCE_NUM="${1:?Usage: $0 <instance_number> [model_name]}"
MODEL="${2:-meta-llama/Meta-Llama-3.1-8B-Instruct}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Map instance number to GPU and config
case "$INSTANCE_NUM" in
    1)
        GPU_ID=0
        CONFIG_FILE="$PROJECT_DIR/config/instance1.yaml"
        VLLM_PORT=8010
        ;;
    2)
        GPU_ID=1
        CONFIG_FILE="$PROJECT_DIR/config/instance2.yaml"
        VLLM_PORT=8011
        ;;
    *)
        echo "Error: Instance number must be 1 or 2 (got $INSTANCE_NUM)"
        echo "For more instances, create additional config files in config/"
        exit 1
        ;;
esac

if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Config file not found: $CONFIG_FILE"
    exit 1
fi

echo "============================================"
echo "  LMCache P2P KV Cache Sharing"
echo "  Instance: $INSTANCE_NUM"
echo "  GPU:      $GPU_ID"
echo "  Model:    $MODEL"
echo "  Port:     $VLLM_PORT"
echo "  Config:   $CONFIG_FILE"
echo "============================================"

# CRITICAL: PYTHONHASHSEED must be consistent across all instances
# for cross-process token hashing to produce matching cache keys.
export PYTHONHASHSEED=123

# UCX transport layer for NIXL
export UCX_TLS=rc

# Point LMCache to our config
export LMCACHE_CONFIG_FILE="$CONFIG_FILE"

# Select GPU
export CUDA_VISIBLE_DEVICES="$GPU_ID"

echo "Launching vLLM with LMCache connector..."

exec vllm serve "$MODEL" \
    --gpu-memory-utilization 0.8 \
    --port "$VLLM_PORT" \
    --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1", "kv_role":"kv_both"}'
