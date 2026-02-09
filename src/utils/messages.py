"""
Message types for communication between controller, workers, and P2P backends.

All messages are serialized with msgspec for efficient ZMQ transport. This
module mirrors the message protocol used by LMCache's controller and worker
components.
"""

import enum
from typing import Any, Dict, List, Optional, Tuple

import msgspec


# ---------------------------------------------------------------------------
# Worker <-> Controller messages
# ---------------------------------------------------------------------------


class RegisterMsg(msgspec.Struct):
    """Sent by a worker to register with the controller."""

    instance_id: str
    worker_id: int
    ip: str
    port: int
    peer_init_url: str


class RegisterRetMsg(msgspec.Struct):
    """Controller response to a registration request."""

    success: bool
    heartbeat_url: Optional[str] = None
    error_msg: Optional[str] = None


class BatchedP2PLookupMsg(msgspec.Struct):
    """Worker asks controller: which peer has these cache chunks?"""

    instance_id: str
    worker_id: int
    hashes: List[int]


class BatchedP2PLookupRetMsg(msgspec.Struct):
    """Controller response with chunk-to-peer mappings.

    layout_info is a list of tuples:
      (instance_id, location, num_hit_chunks, target_peer_init_url)
    """

    layout_info: List[Tuple[str, str, int, str]]


class LookupMsg(msgspec.Struct):
    """External lookup request to the controller REST API."""

    tokens: List[int]
    event_id: str = ""


class LookupRetMsg(msgspec.Struct):
    """Controller response for an external lookup."""

    layout_info: Dict[str, Any]
    event_id: str = ""


class ClearMsg(msgspec.Struct):
    """Request to clear KV cache on a specific instance."""

    instance_id: str
    location: str = "all"


class ClearRetMsg(msgspec.Struct):
    """Response after clearing cache."""

    success: bool
    cleared_count: int = 0


class PinMsg(msgspec.Struct):
    """Request to pin specific KV chunks so they are not evicted."""

    instance_id: str
    tokens: List[int]
    location: str = "LocalCPUBackend"


class PinRetMsg(msgspec.Struct):
    """Response after pinning chunks."""

    success: bool
    pinned_count: int = 0


class MoveMsg(msgspec.Struct):
    """Request to move KV chunks between instances."""

    source_instance_id: str
    target_instance_id: str
    tokens: List[int]


class MoveRetMsg(msgspec.Struct):
    """Response after moving chunks."""

    success: bool
    moved_count: int = 0


class CompressMsg(msgspec.Struct):
    """Request to compress cached KV data."""

    instance_id: str
    location: str = "all"


class CompressRetMsg(msgspec.Struct):
    """Response after compressing cache."""

    success: bool


class ErrorMsg(msgspec.Struct):
    """Generic error response."""

    error: str


# ---------------------------------------------------------------------------
# P2P peer-to-peer messages
# ---------------------------------------------------------------------------


class P2PErrorCode(enum.IntEnum):
    """Error codes for P2P transfer operations."""

    P2P_SERVER_ERROR = 1
    UNKNOWN_MSG_TYPE = 2
    REMOTE_XFER_HANDLER_NOT_INITIALIZED = 3


class BatchedLookupAndGetMsg(msgspec.Struct):
    """Request to retrieve KV chunks from a peer (receiver -> sender)."""

    lookup_id: str
    receiver_id: str
    keys: List[str]
    mem_indexes: List[int]


class BatchedLookupAndGetRetMsg(msgspec.Struct):
    """Response with number of successfully transferred chunks."""

    num_hit_chunks: int


class BatchedLookupAndPutMsg(msgspec.Struct):
    """Request to push KV chunks to a peer (sender -> receiver)."""

    sender_id: str
    keys: List[str]
    offsets: List[int]
    mem_indexes: List[int]


class BatchedLookupAndPutRetMsg(msgspec.Struct):
    """Response with number of chunks received."""

    num_read_chunks: int


class P2PErrorMsg(msgspec.Struct):
    """P2P-specific error response."""

    error_code: int
