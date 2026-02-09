"""
ZMQ socket and networking utilities for controller-worker communication.

Provides helper functions to create and configure ZMQ sockets with consistent
timeout and protocol settings used throughout the P2P workflow.
"""

import logging
from typing import Optional

import zmq
import zmq.asyncio

logger = logging.getLogger(__name__)

# Module-level async ZMQ context (reused across the process)
_zmq_context: Optional[zmq.asyncio.Context] = None


def get_zmq_context() -> zmq.asyncio.Context:
    """Return a shared async ZMQ context, creating one if needed."""
    global _zmq_context
    if _zmq_context is None or _zmq_context.closed:
        _zmq_context = zmq.asyncio.Context()
    return _zmq_context


def create_zmq_socket(
    context: zmq.asyncio.Context,
    url: str,
    protocol: str,
    role: int,
    bind_or_connect: str,
    recv_timeout_ms: int = 30000,
    send_timeout_ms: int = 10000,
) -> zmq.asyncio.Socket:
    """Create and configure a ZMQ async socket.

    Args:
        context: ZMQ async context.
        url: Address in ``host:port`` format (protocol prefix is added).
        protocol: Transport protocol, typically ``"tcp"``.
        role: ZMQ socket type constant (e.g. ``zmq.PUSH``, ``zmq.PULL``).
        bind_or_connect: Either ``"bind"`` or ``"connect"``.
        recv_timeout_ms: Receive timeout in milliseconds.
        send_timeout_ms: Send timeout in milliseconds.

    Returns:
        Configured ZMQ async socket.
    """
    socket = context.socket(role)
    socket.setsockopt(zmq.RCVTIMEO, recv_timeout_ms)
    socket.setsockopt(zmq.SNDTIMEO, send_timeout_ms)
    socket.setsockopt(zmq.LINGER, 0)

    full_url = f"{protocol}://{url}"
    if bind_or_connect == "bind":
        socket.bind(full_url)
        logger.debug("Bound %s socket to %s", _socket_type_name(role), full_url)
    else:
        socket.connect(full_url)
        logger.debug("Connected %s socket to %s", _socket_type_name(role), full_url)

    return socket


def _socket_type_name(role: int) -> str:
    """Human-readable name for a ZMQ socket type."""
    names = {
        zmq.PUSH: "PUSH",
        zmq.PULL: "PULL",
        zmq.REQ: "REQ",
        zmq.REP: "REP",
        zmq.ROUTER: "ROUTER",
        zmq.DEALER: "DEALER",
        zmq.PUB: "PUB",
        zmq.SUB: "SUB",
    }
    return names.get(role, f"type={role}")
