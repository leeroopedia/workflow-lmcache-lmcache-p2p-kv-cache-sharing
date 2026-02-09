#!/usr/bin/env python3
"""
Launch the LMCache Controller API server.

The controller is a lightweight metadata service that coordinates P2P KV cache
sharing across multiple vLLM instances. It tracks which instance holds which
cache chunks and directs peer-to-peer transfers.

Usage:
    python scripts/launch_controller.py
    python scripts/launch_controller.py --config config/controller.yaml
    python scripts/launch_controller.py --host 0.0.0.0 --port 9000

Using the lmcache_controller CLI (if LMCache is installed):
    PYTHONHASHSEED=123 lmcache_controller --host localhost --port 9000 \\
        --monitor-ports '{"pull": 8300, "reply": 8400}'
"""

import argparse
import logging
import sys
from pathlib import Path

import uvicorn

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.controller.api_server import create_app
from src.utils.config import ControllerServerConfig, load_controller_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to controller YAML config file (default: use CLI args)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="localhost",
        help="Controller bind host (default: localhost)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=9000,
        help="Controller REST API port (default: 9000)",
    )
    parser.add_argument(
        "--pull-port",
        type=int,
        default=8300,
        help="ZMQ PULL port for worker heartbeats (default: 8300)",
    )
    parser.add_argument(
        "--reply-port",
        type=int,
        default=8400,
        help="ZMQ ROUTER port for worker requests (default: 8400)",
    )
    parser.add_argument(
        "--health-check-interval",
        type=int,
        default=30,
        help="Health check interval in seconds, 0 to disable (default: 30)",
    )
    parser.add_argument(
        "--worker-timeout",
        type=int,
        default=60,
        help="Worker heartbeat timeout in seconds (default: 60)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.config:
        config = load_controller_config(args.config)
    else:
        config = ControllerServerConfig(
            host=args.host,
            port=args.port,
            pull_port=args.pull_port,
            reply_port=args.reply_port,
            health_check_interval=args.health_check_interval,
            lmcache_worker_timeout=args.worker_timeout,
        )

    logger.info("Starting LMCache Controller on %s:%d", config.host, config.port)
    logger.info("  ZMQ PULL port: %d", config.pull_port)
    logger.info("  ZMQ REPLY port: %d", config.reply_port)
    logger.info("  Health check interval: %ds", config.health_check_interval)

    app = create_app(config)
    uvicorn.run(app, host=config.host, port=config.port, log_level="info")


if __name__ == "__main__":
    main()
