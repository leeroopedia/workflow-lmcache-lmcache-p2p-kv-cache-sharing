"""
FastAPI application for the LMCache Controller REST API.

Exposes endpoints for cluster management (lookup, clear, pin, move, compress)
and serves as the external interface for monitoring and operating the P2P
cache sharing cluster.

Corresponds to ``lmcache.v1.api_server.__main__`` in the LMCache source.
"""

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from src.controller.manager import ControllerManager
from src.utils.config import ControllerServerConfig
from src.utils.messages import (
    ClearMsg,
    CompressMsg,
    LookupMsg,
    MoveMsg,
    PinMsg,
)

logger = logging.getLogger(__name__)


def create_app(config: ControllerServerConfig) -> FastAPI:
    """Build the FastAPI application with all controller endpoints.

    Args:
        config: Controller server configuration.

    Returns:
        Configured FastAPI application with lifespan management.
    """
    manager = ControllerManager(config)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        manager.start()
        logger.info("Controller API server started")
        yield
        manager.stop()
        logger.info("Controller API server stopped")

    app = FastAPI(
        title="LMCache Controller",
        description="Centralized controller for P2P KV cache sharing across vLLM instances",
        version="0.1.0",
        lifespan=lifespan,
    )

    # Store manager on app state for endpoint access
    app.state.manager = manager

    # ------------------------------------------------------------------
    # Endpoints
    # ------------------------------------------------------------------

    @app.get("/health")
    async def health() -> JSONResponse:
        """Health check endpoint."""
        workers = manager.registry.get_live_workers(
            timeout_s=config.lmcache_worker_timeout
        )
        return JSONResponse(
            {
                "status": "healthy",
                "live_workers": len(workers),
                "worker_ids": [
                    f"{w.instance_id}/{w.worker_id}" for w in workers
                ],
            }
        )

    @app.post("/lookup")
    async def lookup(msg: LookupMsg) -> JSONResponse:
        """Look up KV cache locations for a token sequence.

        Example:
            POST /lookup
            {"tokens": [128000, 849, 21435, ...]}
        """
        result = await manager.handle_lookup(msg)
        return JSONResponse(
            {"layout_info": result.layout_info, "event_id": result.event_id}
        )

    @app.post("/clear")
    async def clear(msg: ClearMsg) -> JSONResponse:
        """Clear KV cache entries for an instance.

        Example:
            POST /clear
            {"instance_id": "lmcache_instance_1", "location": "all"}
        """
        result = await manager.handle_clear(msg)
        return JSONResponse(
            {"success": result.success, "cleared_count": result.cleared_count}
        )

    @app.post("/pin")
    async def pin(msg: PinMsg) -> JSONResponse:
        """Pin specific KV chunks to prevent eviction.

        Example:
            POST /pin
            {"instance_id": "lmcache_instance_1", "tokens": [128000, 849, ...]}
        """
        result = await manager.handle_pin(msg)
        return JSONResponse(
            {"success": result.success, "pinned_count": result.pinned_count}
        )

    @app.post("/move")
    async def move(msg: MoveMsg) -> JSONResponse:
        """Move KV chunks between instances.

        Example:
            POST /move
            {"source_instance_id": "inst_1", "target_instance_id": "inst_2",
             "tokens": [128000, 849, ...]}
        """
        result = await manager.handle_move(msg)
        return JSONResponse(
            {"success": result.success, "moved_count": result.moved_count}
        )

    @app.post("/compress")
    async def compress(msg: CompressMsg) -> JSONResponse:
        """Compress cached KV data on an instance.

        Example:
            POST /compress
            {"instance_id": "lmcache_instance_1"}
        """
        result = await manager.handle_compress(msg)
        return JSONResponse({"success": result.success})

    @app.get("/workers")
    async def list_workers() -> JSONResponse:
        """List all registered workers and their status."""
        workers = manager.registry.get_all_workers()
        return JSONResponse(
            {
                "workers": [
                    {
                        "instance_id": w.instance_id,
                        "worker_id": w.worker_id,
                        "ip": w.ip,
                        "port": w.port,
                        "peer_init_url": w.peer_init_url,
                        "kv_locations": {
                            loc: len(hashes)
                            for loc, hashes in w.kv_keys.items()
                        },
                    }
                    for w in workers
                ]
            }
        )

    return app
