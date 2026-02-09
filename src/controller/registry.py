"""
Worker and KV chunk registry for the LMCache controller.

The registry tracks which worker instances are alive and which KV cache chunks
each worker holds. It is the source of truth for cache-location lookups that
drive peer-to-peer transfers.
"""

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)


@dataclass
class WorkerInfo:
    """Metadata about one registered LMCache worker."""

    instance_id: str
    worker_id: int
    ip: str
    port: int
    peer_init_url: str
    last_heartbeat: float = field(default_factory=time.time)
    kv_keys: Dict[str, Set[int]] = field(default_factory=dict)
    # kv_keys maps location -> set of chunk hashes


class WorkerRegistry:
    """Thread-safe registry of workers and their KV cache contents.

    The controller uses this to answer "who has chunk X?" queries. Workers
    send incremental updates (admit/evict) via the controller's ZMQ sockets,
    and this registry applies them.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # (instance_id, worker_id) -> WorkerInfo
        self._workers: Dict[Tuple[str, int], WorkerInfo] = {}
        # chunk_hash -> set of (instance_id, worker_id, location)
        self._chunk_index: Dict[int, Set[Tuple[str, int, str]]] = {}

    def register_worker(
        self,
        instance_id: str,
        worker_id: int,
        ip: str,
        port: int,
        peer_init_url: str,
    ) -> bool:
        """Register a new worker or update an existing one.

        Args:
            instance_id: Unique identifier for the vLLM instance.
            worker_id: Worker rank within the instance (for tensor-parallel).
            ip: Worker IP address.
            port: Worker communication port.
            peer_init_url: NIXL initialization URL for P2P transfers.

        Returns:
            True if registration succeeded.
        """
        key = (instance_id, worker_id)
        with self._lock:
            if key in self._workers:
                logger.info("Re-registering worker %s", key)
                self._workers[key].peer_init_url = peer_init_url
                self._workers[key].last_heartbeat = time.time()
            else:
                self._workers[key] = WorkerInfo(
                    instance_id=instance_id,
                    worker_id=worker_id,
                    ip=ip,
                    port=port,
                    peer_init_url=peer_init_url,
                )
                logger.info(
                    "Registered worker %s at %s (peer_init=%s)",
                    key,
                    f"{ip}:{port}",
                    peer_init_url,
                )
        return True

    def update_heartbeat(self, instance_id: str, worker_id: int) -> None:
        """Record a heartbeat from a worker."""
        key = (instance_id, worker_id)
        with self._lock:
            if key in self._workers:
                self._workers[key].last_heartbeat = time.time()

    def admit_chunks(
        self,
        instance_id: str,
        worker_id: int,
        location: str,
        chunk_hashes: List[int],
    ) -> None:
        """Record that a worker now holds the given cache chunks.

        Args:
            instance_id: Instance that holds the chunks.
            worker_id: Worker rank.
            location: Storage location name (e.g. "LocalCPUBackend").
            chunk_hashes: List of chunk hashes admitted.
        """
        key = (instance_id, worker_id)
        with self._lock:
            worker = self._workers.get(key)
            if worker is None:
                logger.warning("Admit for unknown worker %s", key)
                return
            if location not in worker.kv_keys:
                worker.kv_keys[location] = set()
            for h in chunk_hashes:
                worker.kv_keys[location].add(h)
                entry = (instance_id, worker_id, location)
                if h not in self._chunk_index:
                    self._chunk_index[h] = set()
                self._chunk_index[h].add(entry)

    def evict_chunks(
        self,
        instance_id: str,
        worker_id: int,
        location: str,
        chunk_hashes: List[int],
    ) -> None:
        """Record that a worker no longer holds the given chunks."""
        key = (instance_id, worker_id)
        with self._lock:
            worker = self._workers.get(key)
            if worker is None:
                return
            loc_set = worker.kv_keys.get(location, set())
            for h in chunk_hashes:
                loc_set.discard(h)
                entry = (instance_id, worker_id, location)
                if h in self._chunk_index:
                    self._chunk_index[h].discard(entry)
                    if not self._chunk_index[h]:
                        del self._chunk_index[h]

    def lookup_chunks(
        self,
        chunk_hashes: List[int],
        exclude_instance: Optional[str] = None,
    ) -> List[Tuple[str, str, int, str]]:
        """Find which peers hold a contiguous prefix of the requested chunks.

        The lookup returns as soon as it hits a chunk that no peer holds,
        since KV cache reuse requires a contiguous prefix.

        Args:
            chunk_hashes: Ordered list of chunk hashes to look up.
            exclude_instance: Instance ID to exclude from results (the requester).

        Returns:
            List of ``(instance_id, location, num_hit_chunks, peer_init_url)``
            tuples. Currently returns at most one entry (the best peer).
        """
        with self._lock:
            best_peer: Optional[Tuple[str, int, str]] = None
            hit_count = 0

            for h in chunk_hashes:
                holders = self._chunk_index.get(h, set())
                found = False
                for inst_id, wid, loc in holders:
                    if exclude_instance and inst_id == exclude_instance:
                        continue
                    # Pick the first valid holder for the prefix chain
                    if best_peer is None:
                        best_peer = (inst_id, wid, loc)
                    if (inst_id, wid, loc) == best_peer:
                        hit_count += 1
                        found = True
                        break
                if not found:
                    break

            if best_peer is None or hit_count == 0:
                return []

            inst_id, wid, loc = best_peer
            worker = self._workers.get((inst_id, wid))
            peer_url = worker.peer_init_url if worker else ""
            return [(inst_id, loc, hit_count, peer_url)]

    def clear_worker_kv(
        self, instance_id: str, worker_id: int, location: str = "all"
    ) -> int:
        """Remove all KV entries for a worker. Returns the number cleared."""
        key = (instance_id, worker_id)
        cleared = 0
        with self._lock:
            worker = self._workers.get(key)
            if worker is None:
                return 0
            locations = (
                list(worker.kv_keys.keys())
                if location == "all"
                else [location]
            )
            for loc in locations:
                hashes = worker.kv_keys.pop(loc, set())
                for h in hashes:
                    entry = (instance_id, worker_id, loc)
                    if h in self._chunk_index:
                        self._chunk_index[h].discard(entry)
                        if not self._chunk_index[h]:
                            del self._chunk_index[h]
                cleared += len(hashes)
        return cleared

    def get_live_workers(self, timeout_s: float = 60.0) -> List[WorkerInfo]:
        """Return workers whose last heartbeat is within the timeout."""
        cutoff = time.time() - timeout_s
        with self._lock:
            return [
                w for w in self._workers.values() if w.last_heartbeat >= cutoff
            ]

    def remove_worker(self, instance_id: str, worker_id: int) -> None:
        """Fully remove a worker and all its KV entries."""
        self.clear_worker_kv(instance_id, worker_id, location="all")
        key = (instance_id, worker_id)
        with self._lock:
            self._workers.pop(key, None)
            logger.info("Removed worker %s", key)

    def get_all_workers(self) -> List[WorkerInfo]:
        """Return a snapshot of all registered workers."""
        with self._lock:
            return list(self._workers.values())
