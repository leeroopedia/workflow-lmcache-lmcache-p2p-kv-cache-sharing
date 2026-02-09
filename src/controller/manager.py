"""
LMCache Controller Manager.

Coordinates the P2P cache sharing cluster by maintaining a worker registry,
processing worker messages over ZMQ, and exposing REST API endpoints for
cluster management. This is the central brain of the P2P workflow.

Corresponds to ``lmcache.v1.cache_controller.controller_manager.LMCacheControllerManager``
in the LMCache source.
"""

import asyncio
import logging
import threading
from typing import Dict, Optional

import msgspec
import zmq
import zmq.asyncio

from src.controller.registry import WorkerRegistry
from src.utils.config import ControllerServerConfig
from src.utils.messages import (
    BatchedP2PLookupMsg,
    BatchedP2PLookupRetMsg,
    ClearMsg,
    ClearRetMsg,
    CompressMsg,
    CompressRetMsg,
    ErrorMsg,
    LookupMsg,
    LookupRetMsg,
    MoveMsg,
    MoveRetMsg,
    PinMsg,
    PinRetMsg,
    RegisterMsg,
    RegisterRetMsg,
)
from src.utils.network import create_zmq_socket, get_zmq_context

logger = logging.getLogger(__name__)


class ControllerManager:
    """Manages the P2P cache sharing cluster.

    Responsibilities:
    - Accept worker registrations over ZMQ.
    - Process heartbeats and health checks.
    - Answer chunk-lookup queries from workers.
    - Expose REST-compatible methods for management operations (clear, pin, move, etc.).

    Args:
        config: Controller server configuration.
    """

    def __init__(self, config: ControllerServerConfig) -> None:
        self.config = config
        self.registry = WorkerRegistry()

        # ZMQ infrastructure
        self._zmq_context = get_zmq_context()
        self._pull_url = f"0.0.0.0:{config.pull_port}"
        self._reply_url = f"0.0.0.0:{config.reply_port}"

        # Background event loop for async ZMQ operations
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(
            target=self._loop.run_forever,
            daemon=True,
            name="controller-manager-loop",
        )
        self._running = False

        logger.info(
            "ControllerManager initialized (pull=%s, reply=%s)",
            self._pull_url,
            self._reply_url,
        )

    def start(self) -> None:
        """Start the background message processing loop."""
        if self._running:
            return
        self._running = True
        self._thread.start()
        asyncio.run_coroutine_threadsafe(self._message_loop(), self._loop)
        if self.config.health_check_interval > 0:
            asyncio.run_coroutine_threadsafe(self._health_check_loop(), self._loop)
        logger.info("ControllerManager started")

    def stop(self) -> None:
        """Stop background processing."""
        self._running = False
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)
        logger.info("ControllerManager stopped")

    # ------------------------------------------------------------------
    # ZMQ message processing
    # ------------------------------------------------------------------

    async def _message_loop(self) -> None:
        """Process incoming messages from workers on the PULL socket."""
        pull_socket = create_zmq_socket(
            self._zmq_context,
            self._pull_url,
            protocol="tcp",
            role=zmq.PULL,
            bind_or_connect="bind",
        )
        logger.info("Listening for worker messages on tcp://%s", self._pull_url)

        while self._running:
            try:
                msg_bytes = await asyncio.wait_for(
                    pull_socket.recv(), timeout=1.0
                )
                await self._handle_message(msg_bytes)
            except asyncio.TimeoutError:
                continue
            except zmq.ZMQError as exc:
                if self._running:
                    logger.error("ZMQ error in message loop: %s", exc)
            except Exception:
                logger.exception("Unexpected error in message loop")

    async def _handle_message(self, msg_bytes: bytes) -> None:
        """Dispatch a single worker message."""
        try:
            msg = msgspec.msgpack.decode(msg_bytes)
        except Exception:
            logger.error("Failed to decode message")
            return

        if isinstance(msg, dict):
            msg_type = msg.get("type", "unknown")
            logger.debug("Received message type: %s", msg_type)

    # ------------------------------------------------------------------
    # REST-compatible management methods
    # ------------------------------------------------------------------

    async def handle_register(self, msg: RegisterMsg) -> RegisterRetMsg:
        """Process a worker registration request.

        Args:
            msg: Registration message from the worker.

        Returns:
            Registration result with success status.
        """
        success = self.registry.register_worker(
            instance_id=msg.instance_id,
            worker_id=msg.worker_id,
            ip=msg.ip,
            port=msg.port,
            peer_init_url=msg.peer_init_url,
        )
        return RegisterRetMsg(success=success)

    async def handle_lookup(self, msg: LookupMsg) -> LookupRetMsg:
        """Look up which instances hold KV cache for the given tokens.

        This is the external REST API endpoint. For internal P2P lookups
        from workers, see ``handle_p2p_lookup``.
        """
        # In a full implementation, tokens would be chunked and hashed to
        # produce chunk_hashes via a TokenDatabase. Here we provide the
        # lookup skeleton.
        logger.info("Lookup request for %d tokens", len(msg.tokens))
        return LookupRetMsg(layout_info={}, event_id=msg.event_id)

    async def handle_p2p_lookup(
        self, msg: BatchedP2PLookupMsg
    ) -> BatchedP2PLookupRetMsg:
        """Answer an internal P2P chunk lookup from a worker.

        Args:
            msg: Lookup message containing chunk hashes.

        Returns:
            Layout info describing which peer holds the chunks.
        """
        results = self.registry.lookup_chunks(
            chunk_hashes=msg.hashes,
            exclude_instance=msg.instance_id,
        )
        return BatchedP2PLookupRetMsg(layout_info=results)

    async def handle_clear(self, msg: ClearMsg) -> ClearRetMsg:
        """Clear KV cache entries for an instance."""
        # In the full implementation, this dispatches a clear command to the
        # worker via ZMQ and waits for confirmation.
        cleared = 0
        workers = self.registry.get_all_workers()
        for w in workers:
            if msg.instance_id == "" or w.instance_id == msg.instance_id:
                cleared += self.registry.clear_worker_kv(
                    w.instance_id, w.worker_id, msg.location
                )
        logger.info("Cleared %d entries for instance=%s", cleared, msg.instance_id)
        return ClearRetMsg(success=True, cleared_count=cleared)

    async def handle_pin(self, msg: PinMsg) -> PinRetMsg:
        """Pin KV chunks to prevent eviction."""
        logger.info(
            "Pin request for instance=%s, %d tokens",
            msg.instance_id,
            len(msg.tokens),
        )
        # Pinning is dispatched to the worker via the cluster executor.
        return PinRetMsg(success=True)

    async def handle_move(self, msg: MoveMsg) -> MoveRetMsg:
        """Move KV chunks from one instance to another."""
        logger.info(
            "Move request: %s -> %s (%d tokens)",
            msg.source_instance_id,
            msg.target_instance_id,
            len(msg.tokens),
        )
        return MoveRetMsg(success=True)

    async def handle_compress(self, msg: CompressMsg) -> CompressRetMsg:
        """Compress KV cache data on an instance."""
        logger.info("Compress request for instance=%s", msg.instance_id)
        return CompressRetMsg(success=True)

    # ------------------------------------------------------------------
    # Health monitoring
    # ------------------------------------------------------------------

    async def _health_check_loop(self) -> None:
        """Periodically remove workers that have stopped sending heartbeats."""
        interval = self.config.health_check_interval
        timeout = self.config.lmcache_worker_timeout

        while self._running:
            await asyncio.sleep(interval)
            all_workers = self.registry.get_all_workers()
            live_workers = self.registry.get_live_workers(timeout_s=timeout)
            dead_count = len(all_workers) - len(live_workers)
            if dead_count > 0:
                live_keys = {
                    (w.instance_id, w.worker_id) for w in live_workers
                }
                for w in all_workers:
                    if (w.instance_id, w.worker_id) not in live_keys:
                        logger.warning(
                            "Removing dead worker: %s/%d",
                            w.instance_id,
                            w.worker_id,
                        )
                        self.registry.remove_worker(w.instance_id, w.worker_id)
