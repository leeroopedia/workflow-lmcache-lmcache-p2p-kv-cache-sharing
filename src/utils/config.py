"""
Configuration loader for LMCache P2P KV Cache Sharing.

Reads YAML configuration files and environment variable overrides to produce
validated settings for the controller, worker, and P2P backends.
"""

import os
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

logger = logging.getLogger(__name__)


@dataclass
class P2PConfig:
    """P2P-specific configuration for a single vLLM/LMCache instance."""

    enable_p2p: bool = False
    p2p_host: str = "localhost"
    p2p_init_ports: int = 8200
    p2p_lookup_ports: int = 8201
    transfer_channel: str = "nixl"


@dataclass
class ControllerConnectionConfig:
    """Configuration for connecting a worker to the controller."""

    enable_controller: bool = False
    lmcache_instance_id: str = "lmcache_instance_default"
    controller_pull_url: str = "localhost:8300"
    controller_reply_url: str = "localhost:8400"
    lmcache_worker_ports: int = 8500


@dataclass
class CacheConfig:
    """Cache storage configuration."""

    chunk_size: int = 256
    local_cpu: bool = True
    max_local_cpu_size: int = 5  # GB
    enable_async_loading: bool = True


@dataclass
class ExtraConfig:
    """Performance tuning knobs."""

    lookup_backoff_time: float = 0.001
    p2p_socket_recv_timeout_ms: int = 30000
    p2p_socket_send_timeout_ms: int = 10000
    p2p_max_retry_count: int = 3


@dataclass
class InstanceConfig:
    """Complete configuration for one vLLM instance with P2P sharing."""

    cache: CacheConfig = field(default_factory=CacheConfig)
    p2p: P2PConfig = field(default_factory=P2PConfig)
    controller: ControllerConnectionConfig = field(
        default_factory=ControllerConnectionConfig
    )
    extra: ExtraConfig = field(default_factory=ExtraConfig)


@dataclass
class ControllerServerConfig:
    """Configuration for the LMCache controller server."""

    host: str = "localhost"
    port: int = 9000
    pull_port: int = 8300
    reply_port: int = 8400
    health_check_interval: int = 30
    lmcache_worker_timeout: int = 60
    full_sync_completion_threshold: float = 0.8
    full_sync_timeout_s: float = 300.0


def load_instance_config(config_path: str) -> InstanceConfig:
    """Load and validate an instance configuration from a YAML file.

    Args:
        config_path: Path to YAML configuration file.

    Returns:
        Parsed InstanceConfig with all sections populated.

    Raises:
        FileNotFoundError: If config_path does not exist.
        yaml.YAMLError: If the YAML is malformed.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path) as f:
        raw: Dict[str, Any] = yaml.safe_load(f) or {}

    extra_raw = raw.get("extra_config", {})

    config = InstanceConfig(
        cache=CacheConfig(
            chunk_size=raw.get("chunk_size", 256),
            local_cpu=raw.get("local_cpu", True),
            max_local_cpu_size=raw.get("max_local_cpu_size", 5),
            enable_async_loading=raw.get("enable_async_loading", True),
        ),
        p2p=P2PConfig(
            enable_p2p=raw.get("enable_p2p", False),
            p2p_host=raw.get("p2p_host", "localhost"),
            p2p_init_ports=raw.get("p2p_init_ports", 8200),
            p2p_lookup_ports=raw.get("p2p_lookup_ports", 8201),
            transfer_channel=raw.get("transfer_channel", "nixl"),
        ),
        controller=ControllerConnectionConfig(
            enable_controller=raw.get("enable_controller", False),
            lmcache_instance_id=raw.get(
                "lmcache_instance_id", "lmcache_instance_default"
            ),
            controller_pull_url=raw.get("controller_pull_url", "localhost:8300"),
            controller_reply_url=raw.get("controller_reply_url", "localhost:8400"),
            lmcache_worker_ports=raw.get("lmcache_worker_ports", 8500),
        ),
        extra=ExtraConfig(
            lookup_backoff_time=extra_raw.get("lookup_backoff_time", 0.001),
            p2p_socket_recv_timeout_ms=extra_raw.get(
                "p2p_socket_recv_timeout_ms", 30000
            ),
            p2p_socket_send_timeout_ms=extra_raw.get(
                "p2p_socket_send_timeout_ms", 10000
            ),
            p2p_max_retry_count=extra_raw.get("p2p_max_retry_count", 3),
        ),
    )

    _apply_env_overrides(config)
    _validate_config(config)

    logger.info(
        "Loaded instance config: instance_id=%s, p2p=%s, controller=%s",
        config.controller.lmcache_instance_id,
        config.p2p.enable_p2p,
        config.controller.enable_controller,
    )
    return config


def load_controller_config(config_path: Optional[str] = None) -> ControllerServerConfig:
    """Load the controller server configuration.

    Args:
        config_path: Optional path to YAML config. If None, uses defaults.

    Returns:
        Parsed ControllerServerConfig.
    """
    if config_path is None:
        return ControllerServerConfig()

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Controller config file not found: {config_path}")

    with open(path) as f:
        raw: Dict[str, Any] = yaml.safe_load(f) or {}

    monitor = raw.get("monitor_ports", {})

    return ControllerServerConfig(
        host=raw.get("host", "localhost"),
        port=raw.get("port", 9000),
        pull_port=monitor.get("pull", 8300),
        reply_port=monitor.get("reply", 8400),
        health_check_interval=raw.get("health_check_interval", 30),
        lmcache_worker_timeout=raw.get("lmcache_worker_timeout", 60),
        full_sync_completion_threshold=raw.get("full_sync_completion_threshold", 0.8),
        full_sync_timeout_s=raw.get("full_sync_timeout_s", 300.0),
    )


def _apply_env_overrides(config: InstanceConfig) -> None:
    """Apply LMCACHE_* environment variable overrides."""
    env_map = {
        "LMCACHE_CHUNK_SIZE": ("cache", "chunk_size", int),
        "LMCACHE_LOCAL_CPU": ("cache", "local_cpu", lambda v: v.lower() == "true"),
        "LMCACHE_ENABLE_P2P": ("p2p", "enable_p2p", lambda v: v.lower() == "true"),
        "LMCACHE_P2P_HOST": ("p2p", "p2p_host", str),
        "LMCACHE_P2P_INIT_PORTS": ("p2p", "p2p_init_ports", int),
        "LMCACHE_P2P_LOOKUP_PORTS": ("p2p", "p2p_lookup_ports", int),
        "LMCACHE_ENABLE_CONTROLLER": (
            "controller",
            "enable_controller",
            lambda v: v.lower() == "true",
        ),
        "LMCACHE_INSTANCE_ID": ("controller", "lmcache_instance_id", str),
    }

    for env_var, (section, attr, converter) in env_map.items():
        value = os.environ.get(env_var)
        if value is not None:
            section_obj = getattr(config, section)
            setattr(section_obj, attr, converter(value))
            logger.debug("Env override: %s = %s", env_var, value)


def _validate_config(config: InstanceConfig) -> None:
    """Validate configuration consistency."""
    if config.p2p.enable_p2p and config.p2p.transfer_channel != "nixl":
        raise ValueError(
            f"P2P mode requires transfer_channel='nixl', "
            f"got '{config.p2p.transfer_channel}'"
        )

    if config.controller.enable_controller and not config.p2p.enable_p2p:
        raise ValueError("Controller registration requires enable_p2p=True")

    if config.cache.chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {config.cache.chunk_size}")
