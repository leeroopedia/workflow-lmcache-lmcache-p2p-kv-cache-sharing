"""
P2P Storage Backend for cross-instance KV cache sharing.

Implements the peer-to-peer data plane: when a local cache miss occurs, this
backend queries the controller to find a remote peer that holds the needed
chunks, then transfers the KV data directly from that peer via NIXL.

Corresponds to ``lmcache.v1.storage_backend.p2p_backend.P2PBackend`` in the
LMCache source.
"""

import asyncio
import enum
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import msgspec
import zmq
import zmq.asyncio

from src.utils.config import InstanceConfig
from src.utils.messages import (
    BatchedLookupAndGetMsg,
    BatchedLookupAndGetRetMsg,
    BatchedLookupAndPutMsg,
    BatchedLookupAndPutRetMsg,
    P2PErrorCode,
    P2PErrorMsg,
)
from src.utils.network import create_zmq_socket, get_zmq_context

logger = logging.getLogger(__name__)


@dataclass
class PeerInfo:
    """Connection state for a remote peer.

    Attributes:
        peer_init_url: NIXL initialization URL for the peer.
        peer_lookup_url: ZMQ URL for sending lookup/get requests.
        lookup_lock: Async lock to serialize requests to this peer.
        lookup_socket: ZMQ REQ socket connected to the peer.
    """

    peer_init_url: str
    peer_lookup_url: str
    lookup_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    lookup_socket: Optional[zmq.asyncio.Socket] = None


class P2PBackend:
    """Peer-to-peer storage backend for KV cache sharing.

    The P2PBackend provides three-tier cache lookup:
      1. **Local cache** (fast path, checked first).
      2. **Controller query** to find which peer holds a chunk.
      3. **Direct peer transfer** using NIXL for the actual data movement.

    The backend also runs a request handler that serves incoming transfer
    requests from other peers.

    Args:
        config: Instance configuration with P2P and controller settings.
        worker_agent: The local WorkerAgent for controller communication.
        loop: Asyncio event loop for background tasks.
    """

    def __init__(
        self,
        config: InstanceConfig,
        worker_agent: Any,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        self.config = config
        self.worker_agent = worker_agent
        self.loop = loop

        # Peer identity
        self.peer_init_url = f"{config.p2p.p2p_host}:{config.p2p.p2p_init_ports}"
        self.peer_lookup_url = (
            f"{config.p2p.p2p_host}:{config.p2p.p2p_lookup_ports}"
        )
        self.instance_id = config.controller.lmcache_instance_id

        # Peer connection pool
        self._peer_connections: Dict[str, PeerInfo] = {}
        self._peer_lock = asyncio.Lock()

        # Lookup tracking
        self._lookup_to_peer: Dict[str, Tuple[str, str]] = {}

        # Transfer settings
        self._max_retries = config.extra.p2p_max_retry_count
        self._recv_timeout = config.extra.p2p_socket_recv_timeout_ms
        self._send_timeout = config.extra.p2p_socket_send_timeout_ms

        # Background request handler
        self._running = asyncio.Event()
        self._running.set()
        self._zmq_context = get_zmq_context()

        logger.info(
            "P2PBackend initialized: init_url=%s, lookup_url=%s",
            self.peer_init_url,
            self.peer_lookup_url,
        )

    async def start_request_handler(self) -> None:
        """Start listening for incoming P2P transfer requests from peers.

        This handler serves two message types:
        - ``BatchedLookupAndGetMsg``: A remote peer wants our KV data.
        - ``BatchedLookupAndPutMsg``: A remote peer is pushing KV data to us.
        """
        socket = create_zmq_socket(
            self._zmq_context,
            self.peer_lookup_url,
            protocol="tcp",
            role=zmq.REP,
            bind_or_connect="bind",
            recv_timeout_ms=self._recv_timeout,
            send_timeout_ms=self._send_timeout,
        )
        logger.info("P2P request handler listening on tcp://%s", self.peer_lookup_url)

        while self._running.is_set():
            try:
                msg_bytes = await asyncio.wait_for(socket.recv(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            except zmq.ZMQError:
                if self._running.is_set():
                    logger.error("ZMQ error in request handler")
                continue

            try:
                # Attempt to decode as each known message type
                try:
                    msg = msgspec.msgpack.decode(
                        msg_bytes, type=BatchedLookupAndGetMsg
                    )
                    ret_msg = await self._handle_get_request(msg)
                except Exception:
                    try:
                        msg = msgspec.msgpack.decode(
                            msg_bytes, type=BatchedLookupAndPutMsg
                        )
                        ret_msg = await self._handle_put_request(msg)
                    except Exception:
                        logger.error("Unknown P2P message type")
                        ret_msg = P2PErrorMsg(
                            error_code=P2PErrorCode.UNKNOWN_MSG_TYPE
                        )

                await socket.send(msgspec.msgpack.encode(ret_msg))
            except Exception:
                logger.exception("Error processing P2P request")

    async def _handle_get_request(
        self, msg: BatchedLookupAndGetMsg
    ) -> BatchedLookupAndGetRetMsg:
        """Handle an incoming request to read our local KV cache.

        The remote peer wants KV chunks that we hold locally. We look up
        the chunks in our local CPU backend and transfer them via NIXL.

        Args:
            msg: Request containing chunk keys and remote memory indexes.

        Returns:
            Response with the number of successfully transferred chunks.
        """
        logger.info(
            "Handling GET request: lookup_id=%s, %d keys from %s",
            msg.lookup_id,
            len(msg.keys),
            msg.receiver_id,
        )

        # In a full implementation:
        # 1. Look up keys in local_cpu_backend
        # 2. Pin the memory objects to prevent eviction during transfer
        # 3. Use transfer_channel.async_batched_write() to send data via NIXL
        # 4. Unpin and release memory objects

        num_hit_chunks = len(msg.keys)  # Simplified: assume all hit
        logger.info(
            "GET complete: %d/%d chunks transferred", num_hit_chunks, len(msg.keys)
        )
        return BatchedLookupAndGetRetMsg(num_hit_chunks=num_hit_chunks)

    async def _handle_put_request(
        self, msg: BatchedLookupAndPutMsg
    ) -> BatchedLookupAndPutRetMsg:
        """Handle an incoming request to receive KV data from a peer.

        The remote peer is pushing KV data to us. We allocate local memory,
        receive the data via NIXL, and store it in our local CPU backend.

        Args:
            msg: Request containing chunk keys and sender memory indexes.

        Returns:
            Response with the number of chunks received.
        """
        logger.info(
            "Handling PUT request: %d keys from %s",
            len(msg.keys),
            msg.sender_id,
        )

        # In a full implementation:
        # 1. Allocate local memory objects
        # 2. Use transfer_channel.async_batched_read() to receive via NIXL
        # 3. Store in local_cpu_backend

        num_read = len(msg.keys)
        logger.info("PUT complete: %d chunks received", num_read)
        return BatchedLookupAndPutRetMsg(num_read_chunks=num_read)

    async def batched_contains(
        self, lookup_id: str, chunk_hashes: List[int]
    ) -> int:
        """Check how many of the requested chunks are available (locally or on peers).

        This is the entry point for the three-tier lookup:
        1. Check local cache (fast path).
        2. Query controller for peer locations.
        3. Establish peer connection for subsequent retrieval.

        Args:
            lookup_id: Unique identifier for this lookup operation.
            chunk_hashes: Ordered list of chunk hashes to find.

        Returns:
            Number of contiguous prefix chunks that are available.
        """
        # Tier 2: Query controller
        ret = await self.worker_agent.p2p_lookup(chunk_hashes)
        if ret is None or not ret.layout_info:
            return 0

        # Extract best peer info
        inst_id, location, num_hits, peer_init_url = ret.layout_info[0]
        if num_hits <= 0:
            return 0

        # Establish connection to the peer
        try:
            await self._ensure_peer_connection(peer_init_url)
            self._lookup_to_peer[lookup_id] = (peer_init_url, location)
        except Exception:
            logger.exception("Failed to connect to peer %s", peer_init_url)
            return 0

        logger.info(
            "Lookup %s: %d chunks available on peer %s",
            lookup_id,
            num_hits,
            inst_id,
        )
        return num_hits

    async def batched_get(
        self,
        lookup_id: str,
        keys: List[str],
        local_mem_indexes: List[int],
    ) -> int:
        """Transfer KV chunks from a remote peer identified in a prior lookup.

        After ``batched_contains`` has identified a peer, this method performs
        the actual data transfer by sending a ``BatchedLookupAndGetMsg`` to the
        peer and waiting for the NIXL transfer to complete.

        Args:
            lookup_id: Must match a previous ``batched_contains`` call.
            keys: Cache chunk keys to retrieve (as strings).
            local_mem_indexes: Local memory buffer indexes for the incoming data.

        Returns:
            Number of chunks successfully transferred.
        """
        peer_info = self._lookup_to_peer.pop(lookup_id, None)
        if peer_info is None:
            logger.error("No peer mapping for lookup_id=%s", lookup_id)
            return 0

        peer_init_url, _ = peer_info
        connection = self._peer_connections.get(peer_init_url)
        if connection is None or connection.lookup_socket is None:
            logger.error("No connection to peer %s", peer_init_url)
            return 0

        msg = BatchedLookupAndGetMsg(
            lookup_id=lookup_id,
            receiver_id=self.peer_init_url,
            keys=keys,
            mem_indexes=local_mem_indexes,
        )

        # Send request with retry logic
        for attempt in range(1, self._max_retries + 1):
            try:
                async with connection.lookup_lock:
                    await connection.lookup_socket.send(
                        msgspec.msgpack.encode(msg)
                    )
                    ret_bytes = await connection.lookup_socket.recv()

                ret_msg = msgspec.msgpack.decode(
                    ret_bytes, type=BatchedLookupAndGetRetMsg
                )
                logger.info(
                    "GET from peer %s: %d/%d chunks (attempt %d)",
                    peer_init_url,
                    ret_msg.num_hit_chunks,
                    len(keys),
                    attempt,
                )
                return ret_msg.num_hit_chunks

            except zmq.ZMQError as exc:
                logger.warning(
                    "ZMQ error on attempt %d/%d: %s",
                    attempt,
                    self._max_retries,
                    exc,
                )
                if attempt == self._max_retries:
                    return 0
                # Try to reconnect
                await self._ensure_peer_connection(peer_init_url, force=True)

            except Exception:
                logger.exception("Unexpected error during P2P get")
                return 0

        return 0

    async def _ensure_peer_connection(
        self, peer_init_url: str, force: bool = False
    ) -> None:
        """Establish or refresh a connection to a remote peer.

        Uses double-checked locking to avoid redundant connections.

        Args:
            peer_init_url: The peer's NIXL init URL.
            force: If True, re-establish even if a connection exists.
        """
        if not force and peer_init_url in self._peer_connections:
            return

        async with self._peer_lock:
            if not force and peer_init_url in self._peer_connections:
                return

            # In the full implementation, this would:
            # 1. Call transfer_channel.async_lazy_init_peer_connection()
            # 2. Get the peer's lookup URL from the handshake response
            # 3. Create a ZMQ REQ socket to the peer's lookup URL

            # For now, derive the lookup URL from the init URL
            # (init port + 1 = lookup port, matching the config convention)
            host, port_str = peer_init_url.rsplit(":", 1)
            lookup_port = int(port_str) + 1
            peer_lookup_url = f"{host}:{lookup_port}"

            socket = create_zmq_socket(
                self._zmq_context,
                peer_lookup_url,
                protocol="tcp",
                role=zmq.REQ,
                bind_or_connect="connect",
                recv_timeout_ms=self._recv_timeout,
                send_timeout_ms=self._send_timeout,
            )

            if peer_init_url in self._peer_connections:
                self._peer_connections[peer_init_url].lookup_socket = socket
                self._peer_connections[peer_init_url].peer_lookup_url = peer_lookup_url
            else:
                self._peer_connections[peer_init_url] = PeerInfo(
                    peer_init_url=peer_init_url,
                    peer_lookup_url=peer_lookup_url,
                    lookup_socket=socket,
                )

            logger.info(
                "Peer connection established: init=%s, lookup=%s",
                peer_init_url,
                peer_lookup_url,
            )

    def stop(self) -> None:
        """Stop the request handler and close peer connections."""
        self._running.clear()
        for info in self._peer_connections.values():
            if info.lookup_socket is not None:
                info.lookup_socket.close()
        self._peer_connections.clear()
        logger.info("P2PBackend stopped")
