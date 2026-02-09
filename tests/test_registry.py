"""Tests for the worker and KV chunk registry."""

import time

import pytest

from src.controller.registry import WorkerRegistry


@pytest.fixture
def registry() -> WorkerRegistry:
    """Create a fresh registry with two registered workers."""
    reg = WorkerRegistry()
    reg.register_worker("inst_1", 0, "10.0.0.1", 8500, "10.0.0.1:8200")
    reg.register_worker("inst_2", 0, "10.0.0.2", 8501, "10.0.0.2:8202")
    return reg


def test_register_worker(registry: WorkerRegistry) -> None:
    """Workers are registered and retrievable."""
    workers = registry.get_all_workers()
    assert len(workers) == 2
    ids = {w.instance_id for w in workers}
    assert ids == {"inst_1", "inst_2"}


def test_admit_and_lookup(registry: WorkerRegistry) -> None:
    """Admitted chunks can be found via lookup."""
    registry.admit_chunks("inst_1", 0, "LocalCPUBackend", [100, 200, 300])

    results = registry.lookup_chunks([100, 200, 300])
    assert len(results) == 1
    inst_id, location, num_hits, peer_url = results[0]
    assert inst_id == "inst_1"
    assert num_hits == 3
    assert peer_url == "10.0.0.1:8200"


def test_lookup_excludes_self(registry: WorkerRegistry) -> None:
    """Lookup excludes the requesting instance."""
    registry.admit_chunks("inst_1", 0, "LocalCPUBackend", [100, 200])

    results = registry.lookup_chunks([100, 200], exclude_instance="inst_1")
    assert len(results) == 0


def test_lookup_prefix_only(registry: WorkerRegistry) -> None:
    """Lookup returns only the contiguous prefix of hits."""
    registry.admit_chunks("inst_1", 0, "LocalCPUBackend", [100, 200])
    # Chunk 300 is NOT admitted

    results = registry.lookup_chunks([100, 200, 300])
    assert len(results) == 1
    _, _, num_hits, _ = results[0]
    assert num_hits == 2  # Only the first two (contiguous prefix)


def test_evict_chunks(registry: WorkerRegistry) -> None:
    """Evicted chunks are no longer found."""
    registry.admit_chunks("inst_1", 0, "LocalCPUBackend", [100, 200])
    registry.evict_chunks("inst_1", 0, "LocalCPUBackend", [200])

    results = registry.lookup_chunks([100, 200])
    assert len(results) == 1
    _, _, num_hits, _ = results[0]
    assert num_hits == 1  # Only chunk 100 remains


def test_clear_worker_kv(registry: WorkerRegistry) -> None:
    """Clearing a worker removes all its KV entries."""
    registry.admit_chunks("inst_1", 0, "LocalCPUBackend", [100, 200, 300])
    cleared = registry.clear_worker_kv("inst_1", 0)
    assert cleared == 3

    results = registry.lookup_chunks([100])
    assert len(results) == 0


def test_remove_worker(registry: WorkerRegistry) -> None:
    """Removing a worker cleans up all state."""
    registry.admit_chunks("inst_1", 0, "LocalCPUBackend", [100])
    registry.remove_worker("inst_1", 0)

    workers = registry.get_all_workers()
    assert len(workers) == 1
    assert workers[0].instance_id == "inst_2"

    results = registry.lookup_chunks([100])
    assert len(results) == 0


def test_heartbeat_and_liveness(registry: WorkerRegistry) -> None:
    """Live workers are tracked via heartbeats."""
    live = registry.get_live_workers(timeout_s=60.0)
    assert len(live) == 2

    # All workers should be "live" since they were just created
    live = registry.get_live_workers(timeout_s=0.0)
    # With timeout_s=0, all workers appear dead
    assert len(live) == 0
