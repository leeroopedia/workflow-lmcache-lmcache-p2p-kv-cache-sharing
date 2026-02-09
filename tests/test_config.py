"""Tests for configuration loading and validation."""

import os
import tempfile
from pathlib import Path

import pytest
import yaml

from src.utils.config import (
    ControllerServerConfig,
    InstanceConfig,
    load_controller_config,
    load_instance_config,
)


@pytest.fixture
def instance_config_path(tmp_path: Path) -> str:
    """Create a temporary instance config YAML file."""
    config = {
        "chunk_size": 256,
        "local_cpu": True,
        "max_local_cpu_size": 5,
        "enable_async_loading": True,
        "enable_p2p": True,
        "p2p_host": "localhost",
        "p2p_init_ports": 8200,
        "p2p_lookup_ports": 8201,
        "transfer_channel": "nixl",
        "enable_controller": True,
        "lmcache_instance_id": "test_instance_1",
        "controller_pull_url": "localhost:8300",
        "controller_reply_url": "localhost:8400",
        "lmcache_worker_ports": 8500,
        "extra_config": {
            "lookup_backoff_time": 0.002,
            "p2p_socket_recv_timeout_ms": 15000,
        },
    }
    path = tmp_path / "test_config.yaml"
    with open(path, "w") as f:
        yaml.dump(config, f)
    return str(path)


@pytest.fixture
def controller_config_path(tmp_path: Path) -> str:
    """Create a temporary controller config YAML file."""
    config = {
        "host": "0.0.0.0",
        "port": 9001,
        "monitor_ports": {"pull": 8301, "reply": 8401},
        "health_check_interval": 15,
        "lmcache_worker_timeout": 30,
    }
    path = tmp_path / "controller_config.yaml"
    with open(path, "w") as f:
        yaml.dump(config, f)
    return str(path)


def test_load_instance_config(instance_config_path: str) -> None:
    """Instance config loads all fields correctly."""
    config = load_instance_config(instance_config_path)

    assert config.cache.chunk_size == 256
    assert config.cache.local_cpu is True
    assert config.p2p.enable_p2p is True
    assert config.p2p.p2p_host == "localhost"
    assert config.p2p.p2p_init_ports == 8200
    assert config.p2p.transfer_channel == "nixl"
    assert config.controller.enable_controller is True
    assert config.controller.lmcache_instance_id == "test_instance_1"
    assert config.extra.lookup_backoff_time == 0.002
    assert config.extra.p2p_socket_recv_timeout_ms == 15000


def test_load_controller_config(controller_config_path: str) -> None:
    """Controller config loads all fields correctly."""
    config = load_controller_config(controller_config_path)

    assert config.host == "0.0.0.0"
    assert config.port == 9001
    assert config.pull_port == 8301
    assert config.reply_port == 8401
    assert config.health_check_interval == 15
    assert config.lmcache_worker_timeout == 30


def test_load_controller_config_defaults() -> None:
    """Controller config uses sensible defaults when no file is provided."""
    config = load_controller_config(None)
    assert config.host == "localhost"
    assert config.port == 9000
    assert config.pull_port == 8300


def test_instance_config_missing_file() -> None:
    """Loading a non-existent config file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_instance_config("/nonexistent/path.yaml")


def test_validation_p2p_without_nixl(tmp_path: Path) -> None:
    """P2P mode requires transfer_channel='nixl'."""
    config = {
        "enable_p2p": True,
        "transfer_channel": "tcp",
        "enable_controller": False,
    }
    path = tmp_path / "bad_config.yaml"
    with open(path, "w") as f:
        yaml.dump(config, f)

    with pytest.raises(ValueError, match="nixl"):
        load_instance_config(str(path))


def test_validation_controller_without_p2p(tmp_path: Path) -> None:
    """Controller registration requires enable_p2p=True."""
    config = {
        "enable_p2p": False,
        "enable_controller": True,
    }
    path = tmp_path / "bad_config.yaml"
    with open(path, "w") as f:
        yaml.dump(config, f)

    with pytest.raises(ValueError, match="enable_p2p"):
        load_instance_config(str(path))
