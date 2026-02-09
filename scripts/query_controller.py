#!/usr/bin/env python3
"""
Query the LMCache controller for cluster status and cache information.

Usage:
    python scripts/query_controller.py health
    python scripts/query_controller.py workers
    python scripts/query_controller.py lookup --tokens 128000 849 21435
    python scripts/query_controller.py clear --instance lmcache_instance_1
"""

import argparse
import json
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

try:
    import httpx
except ImportError:
    logger.error("httpx is required: pip install httpx")
    sys.exit(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "command",
        choices=["health", "workers", "lookup", "clear", "pin", "compress"],
        help="Controller API command",
    )
    parser.add_argument(
        "--host", default="localhost", help="Controller host (default: localhost)"
    )
    parser.add_argument(
        "--port", type=int, default=9000, help="Controller port (default: 9000)"
    )
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        help="Token IDs for lookup/pin commands",
    )
    parser.add_argument(
        "--instance",
        type=str,
        default="",
        help="Instance ID for clear/compress commands",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_url = f"http://{args.host}:{args.port}"

    with httpx.Client(timeout=30.0) as client:
        if args.command == "health":
            resp = client.get(f"{base_url}/health")
        elif args.command == "workers":
            resp = client.get(f"{base_url}/workers")
        elif args.command == "lookup":
            if not args.tokens:
                logger.error("--tokens required for lookup command")
                sys.exit(1)
            resp = client.post(
                f"{base_url}/lookup",
                json={"tokens": args.tokens},
            )
        elif args.command == "clear":
            resp = client.post(
                f"{base_url}/clear",
                json={"instance_id": args.instance, "location": "all"},
            )
        elif args.command == "pin":
            if not args.tokens:
                logger.error("--tokens required for pin command")
                sys.exit(1)
            resp = client.post(
                f"{base_url}/pin",
                json={
                    "instance_id": args.instance or "lmcache_instance_1",
                    "tokens": args.tokens,
                },
            )
        elif args.command == "compress":
            resp = client.post(
                f"{base_url}/compress",
                json={"instance_id": args.instance or "lmcache_instance_1"},
            )
        else:
            logger.error("Unknown command: %s", args.command)
            sys.exit(1)

        resp.raise_for_status()
        print(json.dumps(resp.json(), indent=2))


if __name__ == "__main__":
    main()
