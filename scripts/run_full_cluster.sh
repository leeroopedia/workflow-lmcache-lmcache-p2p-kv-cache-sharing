#!/usr/bin/env bash
# Launch a complete P2P KV cache sharing cluster with controller + 2 instances.
#
# Usage:
#   ./scripts/run_full_cluster.sh [model_name]
#
# This script starts:
#   1. The LMCache controller (metadata coordination)
#   2. vLLM instance 1 on GPU 0
#   3. vLLM instance 2 on GPU 1
#
# Prerequisites:
#   - At least 2 GPUs
#   - NIXL, vLLM, and LMCache installed
#   - pip install -r requirements.txt
#
# To stop: Press Ctrl+C (all child processes will be cleaned up)

set -euo pipefail

MODEL="${1:-meta-llama/Meta-Llama-3.1-8B-Instruct}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# Consistent hashing across processes
export PYTHONHASHSEED=123

# Track PIDs for cleanup
PIDS=()

cleanup() {
    echo ""
    echo "Shutting down cluster..."
    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            echo "  Stopping PID $pid"
            kill "$pid" 2>/dev/null || true
        fi
    done
    wait 2>/dev/null
    echo "Cluster stopped."
}

trap cleanup EXIT INT TERM

# --- Step 1: Launch Controller ---
echo "[Step 1/3] Launching LMCache Controller..."
python "$SCRIPT_DIR/launch_controller.py" \
    --config "$PROJECT_DIR/config/controller.yaml" &
PIDS+=($!)
echo "  Controller PID: ${PIDS[-1]}"

# Wait for controller to be ready
sleep 3

# --- Step 2: Launch Instance 1 ---
echo "[Step 2/3] Launching vLLM Instance 1 (GPU 0)..."
bash "$SCRIPT_DIR/launch_vllm_instance.sh" 1 "$MODEL" &
PIDS+=($!)
echo "  Instance 1 PID: ${PIDS[-1]}"

# --- Step 3: Launch Instance 2 ---
echo "[Step 3/3] Launching vLLM Instance 2 (GPU 1)..."
bash "$SCRIPT_DIR/launch_vllm_instance.sh" 2 "$MODEL" &
PIDS+=($!)
echo "  Instance 2 PID: ${PIDS[-1]}"

echo ""
echo "============================================"
echo "  P2P KV Cache Sharing Cluster Running"
echo "============================================"
echo "  Controller:  http://localhost:9000"
echo "  Instance 1:  http://localhost:8010"
echo "  Instance 2:  http://localhost:8011"
echo ""
echo "  Try:"
echo "    curl http://localhost:9000/health"
echo "    curl http://localhost:9000/workers"
echo ""
echo "  Send requests to either instance:"
echo "    python scripts/send_test_request.py --port 8010"
echo "    python scripts/send_test_request.py --port 8011"
echo ""
echo "  Press Ctrl+C to stop the cluster."
echo "============================================"

# Wait for all children
wait
