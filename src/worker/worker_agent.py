"""
LMCache Worker Agent.

Runs alongside each vLLM instance and handles communication with the
centralized controller. Responsible for:
- Registering with the controller at startup.
- Sending heartbeats to indicate liveness.
- Relaying KV cache admit/evict events to keep the controller's registry current.
- Forwarding P2P lookup requests from the local P2P backend to the controller.

Corresponds to ``lmcache.v1.cache_controller.worker.LMCacheWorker`` in the
LMCache source.
"""

import asyncio
import logging
import threading
from typing import Optional

import msgspec
import zmq
import zmq.asyncio

from src.utils.config import InstanceConfig
from src.utils.messages import (
    BatchedP2PLookupMsg,
    BatchedP2PLookupRetMsg,
    ErrorMsg,
    RegisterMsg,
    RegisterRetMsg,
)
from src.utils.network import create_zmq_socket, get_zmq_context

logger = logging.getLogger(__name__)

DEFAULT_SOCKET_RECV_TIMEOUT_MS = 30000
DEFAULT_SOCKET_SEND_TIMEOUT_MS = 10000


class WorkerAgent:
    """Per-instance agent that communicates with the LMCache controller.

    Each vLLM serving instance runs one WorkerAgent. The agent registers
    with the controller, sends periodic heartbeats, and proxies P2P lookup
    queries from the local P2PBackend to the controller.

    Args:
        config: Full instance configuration.
        worker_id: Tensor-parallel rank (0 for single-GPU).
    """

    def __init__(self, config: InstanceConfig, worker_id: int = 0) -> None:
        self.config = config
        self.instance_id = config.controller.lmcache_instance_id
        self.worker_id = worker_id

        self._zmq_context = get_zmq_context()
        self._recv_timeout = config.extra.p2p_socket_recv_timeout_ms
        self._send_timeout = config.extra.p2p_socket_send_timeout_ms

        # PUSH socket to send heartbeats / KV events to controller
        self._push_socket = create_zmq_socket(
            self._zmq_context,
            config.controller.controller_pull_url,
            protocol="tcp",
            role=zmq.PUSH,
            bind_or_connect="connect",
            recv_timeout_ms=self._recv_timeout,
            send_timeout_ms=self._send_timeout,
        )

        # REQ socket for request-reply with controller (registration, lookups)
        self._req_socket: Optional[zmq.asyncio.Socket] = None
        if config.controller.controller_reply_url:
            self._req_socket = create_zmq_socket(
                self._zmq_context,
                config.controller.controller_reply_url,
                protocol="tcp",
                role=zmq.DEALER,
                bind_or_connect="connect",
                recv_timeout_ms=self._recv_timeout,
                send_timeout_ms=self._send_timeout,
            )

        # P2P identity
        self.p2p_init_url = (
            f"{config.p2p.p2p_host}:{config.p2p.p2p_init_ports}"
            if config.p2p.enable_p2p
            else ""
        )

        # Background event loop
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever,
            daemon=True,
            name=f"worker-agent-{self.instance_id}",
        )
        self._registered = False

        logger.info(
            "WorkerAgent initialized: instance=%s, worker_id=%d",
            self.instance_id,
            self.worker_id,
        )

    def start(self) -> None:
        """Start the background event loop and register with the controller."""
        self._thread.start()
        future = asyncio.run_coroutine_threadsafe(self._register(), self._loop)
        future.result(timeout=30)  # Block until registration completes
        logger.info("WorkerAgent started and registered")

    async def _register(self) -> None:
        """Send a registration message to the controller and process the response."""
        if self._req_socket is None:
            logger.warning("No reply socket configured; skipping registration")
            return

        msg = RegisterMsg(
            instance_id=self.instance_id,
            worker_id=self.worker_id,
            ip=self.config.p2p.p2p_host,
            port=self.config.controller.lmcache_worker_ports,
            peer_init_url=self.p2p_init_url,
        )

        logger.info("Registering with controller...")
        await self._req_socket.send_multipart(
            [b"", msgspec.msgpack.encode(msg)]
        )

        frames = await self._req_socket.recv_multipart()
        ret_bytes = frames[-1]
        ret_msg = msgspec.msgpack.decode(ret_bytes, type=RegisterRetMsg)

        if ret_msg.success:
            self._registered = True
            logger.info("Successfully registered with controller")
            if ret_msg.heartbeat_url:
                logger.info("Heartbeat URL: %s", ret_msg.heartbeat_url)
        else:
            logger.error(
                "Registration failed: %s",
                ret_msg.error_msg or "unknown error",
            )

    async def p2p_lookup(
        self, chunk_hashes: list[int]
    ) -> Optional[BatchedP2PLookupRetMsg]:
        """Query the controller for peers holding the given cache chunks.

        Args:
            chunk_hashes: Ordered list of chunk hashes to look up.

        Returns:
            Lookup result with peer layout info, or None on error.
        """
        if self._req_socket is None:
            logger.error("Cannot perform P2P lookup: no reply socket")
            return None

        msg = BatchedP2PLookupMsg(
            instance_id=self.instance_id,
            worker_id=self.worker_id,
            hashes=chunk_hashes,
        )

        try:
            await self._req_socket.send_multipart(
                [b"", msgspec.msgpack.encode(msg)]
            )
            frames = await self._req_socket.recv_multipart()
            ret_bytes = frames[-1]

            # Try to decode as the expected response type
            try:
                ret_msg = msgspec.msgpack.decode(
                    ret_bytes, type=BatchedP2PLookupRetMsg
                )
                return ret_msg
            except Exception:
                error_msg = msgspec.msgpack.decode(ret_bytes, type=ErrorMsg)
                logger.error("Controller returned error: %s", error_msg.error)
                return None

        except zmq.ZMQError as exc:
            logger.error("ZMQ error during P2P lookup: %s", exc)
            return None

    async def notify_admit(
        self, location: str, chunk_hashes: list[int]
    ) -> None:
        """Notify the controller that new chunks have been admitted locally.

        Args:
            location: Storage backend name (e.g. "LocalCPUBackend").
            chunk_hashes: List of newly admitted chunk hashes.
        """
        payload = {
            "type": "kv_admit",
            "instance_id": self.instance_id,
            "worker_id": self.worker_id,
            "location": location,
            "hashes": chunk_hashes,
        }
        try:
            await self._push_socket.send(msgspec.msgpack.encode(payload))
        except zmq.ZMQError as exc:
            logger.error("Failed to send admit notification: %s", exc)

    async def notify_evict(
        self, location: str, chunk_hashes: list[int]
    ) -> None:
        """Notify the controller that chunks have been evicted locally."""
        payload = {
            "type": "kv_evict",
            "instance_id": self.instance_id,
            "worker_id": self.worker_id,
            "location": location,
            "hashes": chunk_hashes,
        }
        try:
            await self._push_socket.send(msgspec.msgpack.encode(payload))
        except zmq.ZMQError as exc:
            logger.error("Failed to send evict notification: %s", exc)

    def stop(self) -> None:
        """Stop the background loop and close sockets."""
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)
        logger.info("WorkerAgent stopped")
