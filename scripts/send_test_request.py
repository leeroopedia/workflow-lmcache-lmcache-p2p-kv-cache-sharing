#!/usr/bin/env python3
"""
Send test requests to demonstrate P2P KV cache sharing.

Sends the same prompt to two different vLLM instances. The first request
populates the KV cache; the second request (to the other instance) should
reuse the cached data via P2P transfer, resulting in lower latency.

Usage:
    python scripts/send_test_request.py
    python scripts/send_test_request.py --port1 8010 --port2 8011
    python scripts/send_test_request.py --prompt "Explain quantum computing"
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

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
    parser.add_argument("--host", default="localhost", help="vLLM host")
    parser.add_argument("--port1", type=int, default=8010, help="Instance 1 port")
    parser.add_argument("--port2", type=int, default=8011, help="Instance 2 port")
    parser.add_argument(
        "--model",
        default="meta-llama/Meta-Llama-3.1-8B-Instruct",
        help="Model name",
    )
    parser.add_argument(
        "--prompt",
        default=(
            "The history of artificial intelligence began in antiquity, "
            "with myths, stories, and rumors of artificial beings endowed "
            "with intelligence or consciousness by master craftsmen. "
            "Please summarize the key milestones in AI development."
        ),
        help="Prompt to send (use the same prompt to both instances for cache reuse)",
    )
    parser.add_argument("--max-tokens", type=int, default=50, help="Max tokens to generate")
    return parser.parse_args()


def send_completion(
    host: str, port: int, model: str, prompt: str, max_tokens: int
) -> dict:
    """Send a completion request and measure latency.

    Args:
        host: vLLM server host.
        port: vLLM server port.
        model: Model name.
        prompt: Input prompt text.
        max_tokens: Maximum tokens to generate.

    Returns:
        Dict with response text, latency, and token count.
    """
    url = f"http://{host}:{port}/v1/completions"
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }

    start = time.perf_counter()
    with httpx.Client(timeout=120.0) as client:
        response = client.post(url, json=payload)
        response.raise_for_status()
    elapsed = time.perf_counter() - start

    data = response.json()
    text = data["choices"][0]["text"]
    usage = data.get("usage", {})

    return {
        "text": text.strip(),
        "latency_s": elapsed,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
    }


def main() -> None:
    args = parse_args()

    print("=" * 60)
    print("  P2P KV Cache Sharing - Test Requests")
    print("=" * 60)
    print(f"  Model:  {args.model}")
    print(f"  Prompt: {args.prompt[:60]}...")
    print()

    # --- Request 1: Populate cache on Instance 1 ---
    print(f"[1] Sending to Instance 1 (port {args.port1}) - cold cache...")
    try:
        result1 = send_completion(
            args.host, args.port1, args.model, args.prompt, args.max_tokens
        )
        print(f"    Latency:  {result1['latency_s']:.3f}s")
        print(f"    Tokens:   {result1['prompt_tokens']} prompt + {result1['completion_tokens']} completion")
        print(f"    Response: {result1['text'][:100]}...")
    except httpx.ConnectError:
        logger.error(
            "Cannot connect to Instance 1 at %s:%d. Is it running?",
            args.host,
            args.port1,
        )
        sys.exit(1)

    print()

    # Small delay to ensure cache is registered with controller
    time.sleep(1)

    # --- Request 2: Reuse cache on Instance 2 ---
    print(f"[2] Sending to Instance 2 (port {args.port2}) - should use P2P cache...")
    try:
        result2 = send_completion(
            args.host, args.port2, args.model, args.prompt, args.max_tokens
        )
        print(f"    Latency:  {result2['latency_s']:.3f}s")
        print(f"    Tokens:   {result2['prompt_tokens']} prompt + {result2['completion_tokens']} completion")
        print(f"    Response: {result2['text'][:100]}...")
    except httpx.ConnectError:
        logger.error(
            "Cannot connect to Instance 2 at %s:%d. Is it running?",
            args.host,
            args.port2,
        )
        sys.exit(1)

    print()

    # --- Compare ---
    speedup = result1["latency_s"] / max(result2["latency_s"], 0.001)
    saved = result1["latency_s"] - result2["latency_s"]
    print("=" * 60)
    print("  Results")
    print("=" * 60)
    print(f"  Instance 1 (cold):  {result1['latency_s']:.3f}s")
    print(f"  Instance 2 (warm):  {result2['latency_s']:.3f}s")
    print(f"  Speedup:            {speedup:.2f}x")
    print(f"  Time saved:         {saved:.3f}s")
    if saved > 0:
        print("  P2P cache sharing is working!")
    else:
        print("  Note: Cache may not have been fully populated yet.")
        print("  Try running again or with a longer prompt.")
    print("=" * 60)


if __name__ == "__main__":
    main()
