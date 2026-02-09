# P2P KV Cache Sharing for vLLM with LMCache

> Share KV caches across multiple vLLM instances using peer-to-peer transfers, so a prompt computed once benefits every instance in your cluster.

## Overview

### What is this?

When you run multiple vLLM instances behind a load balancer, the same prompt often gets processed independently by each instance. P2P KV Cache Sharing eliminates this redundancy: after one instance computes the KV cache for a prompt, any other instance can reuse that cached data directly, skipping the expensive prefill computation entirely.

### Why use this?

In multi-instance LLM serving deployments, common prompts (system prompts, popular document contexts, repeated instructions) get recomputed on every instance they hit. This wastes GPU time and increases latency. P2P KV Cache Sharing solves this by:

- **Reducing redundant computation** across your serving fleet
- **Lowering time-to-first-token (TTFT)** for repeated prompts
- **Improving GPU utilization** by avoiding duplicate prefill work
- **Scaling cache benefits** cluster-wide instead of per-instance

### When to use this?

This workflow is the right choice when you have:

- **Multiple vLLM instances** serving the same model
- **Repeated prompts** across instances (common system prompts, shared document context, popular queries)
- **Load-balanced deployments** where the same user may hit different instances
- **At least 2 GPUs** with NIXL support for direct peer transfers

**Example use cases:**
- Multi-instance API serving with a shared system prompt
- RAG pipelines where the same documents are queried by different users
- Chat applications with load balancing across GPU servers
- Batch inference where prompt prefixes are shared

---

## Quick Start

### Prerequisites

- Python 3.10+
- At least 2 NVIDIA GPUs
- [vLLM](https://docs.vllm.ai/) >= 0.7.0
- [LMCache](https://github.com/LMCache/LMCache) >= 0.2.0
- [NIXL](https://github.com/ai-dynamo/nixl) (for GPU-direct P2P transfers)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-lmcache-lmcache-p2p-kv-cache-sharing.git
cd workflow-lmcache-lmcache-p2p-kv-cache-sharing
pip install -r requirements.txt
```

Install NIXL separately following [its documentation](https://github.com/ai-dynamo/nixl).

### Basic Usage

**Option A: Launch the full cluster with one command**

```bash
./scripts/run_full_cluster.sh meta-llama/Meta-Llama-3.1-8B-Instruct
```

**Option B: Launch components individually**

```bash
# Terminal 1: Start the controller
python scripts/launch_controller.py --config config/controller.yaml

# Terminal 2: Start vLLM instance 1 (GPU 0)
./scripts/launch_vllm_instance.sh 1

# Terminal 3: Start vLLM instance 2 (GPU 1)
./scripts/launch_vllm_instance.sh 2

# Terminal 4: Test P2P cache sharing
python scripts/send_test_request.py --port1 8010 --port2 8011
```

---

## Project Structure

```
workflow-lmcache-lmcache-p2p-kv-cache-sharing/
├── README.md
├── requirements.txt
├── .gitignore
├── config/                          # YAML configuration files
│   ├── controller.yaml              # Controller server settings
│   ├── instance1.yaml               # vLLM instance 1 (GPU 0) config
│   └── instance2.yaml               # vLLM instance 2 (GPU 1) config
├── scripts/                         # Entry points and operational scripts
│   ├── launch_controller.py         # Start the LMCache controller
│   ├── launch_vllm_instance.sh      # Start a vLLM instance with P2P
│   ├── run_full_cluster.sh          # Start entire cluster (controller + 2 instances)
│   ├── send_test_request.py         # Demonstrate P2P cache reuse
│   └── query_controller.py          # Query controller REST API
├── src/                             # Core implementation
│   ├── controller/                  # Centralized controller components
│   │   ├── api_server.py            # FastAPI REST endpoints
│   │   ├── manager.py               # Controller lifecycle and ZMQ processing
│   │   └── registry.py              # Worker and KV chunk registry
│   ├── worker/                      # Per-instance worker agent
│   │   └── worker_agent.py          # Controller communication and registration
│   ├── backend/                     # Storage backend for P2P transfers
│   │   └── p2p_backend.py           # Three-tier lookup and transfer logic
│   ├── channel/                     # Data transfer layer
│   │   └── nixl_transfer.py         # NIXL-based GPU-direct transfers
│   └── utils/                       # Shared utilities
│       ├── config.py                # YAML config loading and validation
│       ├── messages.py              # ZMQ message types (msgspec)
│       └── network.py               # ZMQ socket helpers
└── tests/                           # Unit tests
    ├── test_config.py               # Configuration loading tests
    └── test_registry.py             # Registry lookup and state tests
```

**Why this structure?** The P2P workflow has three distinct roles — controller, worker, and transfer channel — each separated into its own package under `src/`. Configuration is external in `config/` for easy customization per deployment. Scripts provide clear entry points matching each step of the workflow.

---

## Configuration

Each vLLM instance needs its own YAML configuration file. The key sections are:

### Instance Configuration (config/instance1.yaml)

| Parameter | Description | Default |
|-----------|-------------|---------|
| `chunk_size` | Tokens per KV cache chunk | `256` |
| `local_cpu` | Enable local CPU RAM caching | `True` |
| `max_local_cpu_size` | Max CPU cache size in GB | `5` |
| `enable_p2p` | Enable P2P sharing mode | `True` |
| `p2p_host` | NIXL bind address | `localhost` |
| `p2p_init_ports` | NIXL initialization port (unique per instance) | `8200` |
| `p2p_lookup_ports` | NIXL data request port (unique per instance) | `8201` |
| `transfer_channel` | Transfer backend | `nixl` |
| `enable_controller` | Register with centralized controller | `True` |
| `lmcache_instance_id` | Unique instance identifier | — |
| `controller_pull_url` | Controller ZMQ PULL address | `localhost:8300` |
| `controller_reply_url` | Controller ZMQ ROUTER address | `localhost:8400` |
| `lmcache_worker_ports` | Worker internal port (unique per instance) | `8500` |

### Controller Configuration (config/controller.yaml)

| Parameter | Description | Default |
|-----------|-------------|---------|
| `host` | Controller bind address | `localhost` |
| `port` | REST API port | `9000` |
| `monitor_ports.pull` | ZMQ PULL port for worker messages | `8300` |
| `monitor_ports.reply` | ZMQ ROUTER port for worker requests | `8400` |
| `health_check_interval` | Seconds between health checks (0=disabled) | `30` |
| `lmcache_worker_timeout` | Seconds before a worker is considered dead | `60` |

### Environment Variable Overrides

Any config parameter can be overridden via `LMCACHE_*` environment variables:

```bash
export LMCACHE_ENABLE_P2P=True
export LMCACHE_INSTANCE_ID=my_custom_instance
export LMCACHE_CHUNK_SIZE=512
```

### Critical: Hash Seed Consistency

All processes in the cluster **must** use the same `PYTHONHASHSEED` for cache keys to match across instances:

```bash
export PYTHONHASHSEED=123
```

---

## Detailed Usage

### Step-by-Step Guide

#### Step 1: Launch the LMCache Controller

The controller is a lightweight metadata service — it tracks which instance holds which cache chunks but never touches the actual KV data.

```bash
python scripts/launch_controller.py --config config/controller.yaml
```

Verify it's running:
```bash
curl http://localhost:9000/health
```

#### Step 2: Configure Instances

Each instance needs unique ports. The provided `config/instance1.yaml` and `config/instance2.yaml` are pre-configured for a 2-GPU setup on localhost. For multi-node deployments, update `p2p_host` and `controller_pull_url`/`controller_reply_url` to use the appropriate network addresses.

#### Step 3: Launch vLLM Instances

```bash
# Instance 1 on GPU 0
./scripts/launch_vllm_instance.sh 1

# Instance 2 on GPU 1
./scripts/launch_vllm_instance.sh 2
```

Each instance automatically registers with the controller at startup.

#### Step 4: Send Requests and Observe Cache Reuse

```bash
# Send the same prompt to both instances
python scripts/send_test_request.py --port1 8010 --port2 8011
```

The first request (cold cache) processes the full prefill. The second request (to the other instance) retrieves the KV cache from the first instance via P2P transfer, resulting in lower latency.

#### Step 5: Monitor the Cluster

```bash
# Check cluster health
python scripts/query_controller.py health

# List registered workers
python scripts/query_controller.py workers

# Look up cache for specific tokens
python scripts/query_controller.py lookup --tokens 128000 849 21435

# Clear cache on an instance
python scripts/query_controller.py clear --instance lmcache_instance_1
```

### Network Ports Summary

| Service | Port | Protocol |
|---------|------|----------|
| Controller REST API | 9000 | HTTP |
| Controller ZMQ PULL | 8300 | TCP/ZMQ |
| Controller ZMQ REPLY | 8400 | TCP/ZMQ |
| vLLM Instance 1 API | 8010 | HTTP |
| Instance 1 NIXL init | 8200 | TCP |
| Instance 1 NIXL lookup | 8201 | TCP |
| vLLM Instance 2 API | 8011 | HTTP |
| Instance 2 NIXL init | 8202 | TCP |
| Instance 2 NIXL lookup | 8203 | TCP |

### Adding More Instances

1. Copy `config/instance2.yaml` to `config/instance3.yaml`
2. Update `lmcache_instance_id`, `p2p_init_ports`, `p2p_lookup_ports`, and `lmcache_worker_ports` to unique values
3. Launch with the appropriate `CUDA_VISIBLE_DEVICES` and `LMCACHE_CONFIG_FILE`

---

## How It Works

```
┌──────────────┐         ┌──────────────────┐         ┌──────────────┐
│   vLLM + LM  │  ZMQ    │    Controller    │  ZMQ    │   vLLM + LM  │
│   Cache      │◄───────►│   (metadata)     │◄───────►│   Cache      │
│  Instance 1  │         │                  │         │  Instance 2  │
│   (GPU 0)    │         │  - Registry      │         │   (GPU 1)    │
│              │         │  - Lookup        │         │              │
│  ┌────────┐  │         │  - Health check  │         │  ┌────────┐  │
│  │P2P     │  │         └──────────────────┘         │  │P2P     │  │
│  │Backend │  │◄─────────── NIXL (direct) ──────────►│  │Backend │  │
│  └────────┘  │         KV data transfer              │  └────────┘  │
└──────────────┘                                       └──────────────┘
```

1. **Registration**: Each vLLM instance registers its P2P address with the controller.
2. **Cache population**: When Instance 1 processes a prompt, it stores KV chunks locally and notifies the controller.
3. **Cache lookup**: When Instance 2 gets the same prompt, it asks the controller "who has these chunks?"
4. **P2P transfer**: The controller responds with Instance 1's address. Instance 2 pulls the KV data directly from Instance 1 via NIXL.
5. **Monitoring**: The controller's REST API provides visibility into cluster state.

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions with type hints throughout. Format with:

```bash
pip install ruff
ruff check src/ tests/ scripts/
ruff format src/ tests/ scripts/
```

---

## References

- [LMCache Repository](https://github.com/LMCache/LMCache) — Source implementation
- [LMCache Documentation](https://docs.lmcache.ai) — Official docs
- [P2P Sharing Guide](https://docs.lmcache.ai/kv_cache/p2p_sharing) — P2P-specific documentation
- [NIXL](https://github.com/ai-dynamo/nixl) — Network Interface eXtension Library for GPU-direct transfers
- [vLLM](https://docs.vllm.ai/) — High-throughput LLM serving engine

---

## License

This project is provided for educational and reference purposes. See the [LMCache repository](https://github.com/LMCache/LMCache) for the original implementation's license terms.
