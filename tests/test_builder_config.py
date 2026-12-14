"""
Unit tests for opt-in Polymarket BuilderConfig wiring in src/clients/polymarket_client.py.
"""

from __future__ import annotations

import builtins
import sys
import types
from dataclasses import dataclass
from typing import Any, Optional

from src.clients.polymarket_client import (
    PolymarketClient,
    _build_optional_builder_config,
)

DUMMY_PK = "0x" + "1" * 64

_BUILDER_ENV_VARS = (
    "POLY_BUILDER_API_KEY",
    "POLY_BUILDER_SECRET",
    "POLY_BUILDER_PASSPHRASE",
    "POLY_BUILDER_REMOTE_URL",
    "POLY_BUILDER_REMOTE_TOKEN",
)


def _clear_builder_env(monkeypatch: Any) -> None:
    for name in _BUILDER_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def _install_fake_builder_sdk(monkeypatch: Any) -> None:
    @dataclass
    class BuilderApiKeyCreds:
        key: str
        secret: str
        passphrase: str

    @dataclass
    class RemoteBuilderConfig:
        url: str
        token: Optional[str] = None

    @dataclass
    class BuilderConfig:
        local_builder_creds: Optional[BuilderApiKeyCreds] = None
        remote_builder_config: Optional[RemoteBuilderConfig] = None

    pkg = types.ModuleType("py_builder_signing_sdk")
    cfg = types.ModuleType("py_builder_signing_sdk.config")
    cfg.BuilderApiKeyCreds = BuilderApiKeyCreds
    cfg.RemoteBuilderConfig = RemoteBuilderConfig
    cfg.BuilderConfig = BuilderConfig
    pkg.config = cfg
    monkeypatch.setitem(sys.modules, "py_builder_signing_sdk", pkg)
    monkeypatch.setitem(sys.modules, "py_builder_signing_sdk.config", cfg)


def _install_fake_clob_client(monkeypatch: Any, *, support_builder: bool = True) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    if support_builder:

        class FakeClobClient:
            def __init__(
                self,
                host: str,
                key: str = "",
                chain_id: int = 137,
                signature_type: int = 0,
                funder: Optional[str] = None,
                builder_config: Any = None,
            ) -> None:
                calls.append(
                    {
                        "host": host,
                        "key": key,
                        "chain_id": chain_id,
                        "signature_type": signature_type,
                        "funder": funder,
                        "builder_config": builder_config,
                    }
                )

    else:

        class FakeClobClient:
            def __init__(
                self,
                host: str,
                key: str = "",
                chain_id: int = 137,
                signature_type: int = 0,
                funder: Optional[str] = None,
            ) -> None:
                calls.append(
                    {
                        "host": host,
                        "key": key,
                        "chain_id": chain_id,
                        "signature_type": signature_type,
                        "funder": funder,
                    }
                )

    pkg = types.ModuleType("py_clob_client")
    mod = types.ModuleType("py_clob_client.client")
    mod.ClobClient = FakeClobClient
    pkg.client = mod
    monkeypatch.setitem(sys.modules, "py_clob_client", pkg)
    monkeypatch.setitem(sys.modules, "py_clob_client.client", mod)
    return calls


def test_builder_config_unset_returns_none_and_skips_sdk_import(monkeypatch: Any) -> None:
    _clear_builder_env(monkeypatch)
    real_import = builtins.__import__

    def guard_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("py_builder_signing_sdk"):
            raise AssertionError("py_builder_signing_sdk must not be imported when unset")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guard_import)
    assert _build_optional_builder_config() is None

    calls = _install_fake_clob_client(monkeypatch, support_builder=True)
    client = PolymarketClient(private_key=DUMMY_PK)
    client._ensure_clob()
    assert len(calls) == 1
    assert calls[0]["builder_config"] is None


def test_builder_config_local_creds_injected(monkeypatch: Any) -> None:
    _clear_builder_env(monkeypatch)
    _install_fake_builder_sdk(monkeypatch)
    calls = _install_fake_clob_client(monkeypatch, support_builder=True)

    monkeypatch.setenv("POLY_BUILDER_API_KEY", "key-1")
    monkeypatch.setenv("POLY_BUILDER_SECRET", "sec-1")
    monkeypatch.setenv("POLY_BUILDER_PASSPHRASE", "pass-1")

    client = PolymarketClient(private_key=DUMMY_PK)
    client._ensure_clob()
    assert len(calls) == 1
    bc = calls[0]["builder_config"]
    assert bc is not None
    assert bc.local_builder_creds.key == "key-1"
    assert bc.local_builder_creds.secret == "sec-1"
    assert bc.local_builder_creds.passphrase == "pass-1"


def test_builder_config_remote_url_with_and_without_token(monkeypatch: Any) -> None:
    _clear_builder_env(monkeypatch)
    _install_fake_builder_sdk(monkeypatch)

    calls = _install_fake_clob_client(monkeypatch, support_builder=True)
    monkeypatch.setenv("POLY_BUILDER_REMOTE_URL", "https://signer.example.com/sign")
    PolymarketClient(private_key=DUMMY_PK)._ensure_clob()
    assert calls[0]["builder_config"].remote_builder_config.url == "https://signer.example.com/sign"
    assert calls[0]["builder_config"].remote_builder_config.token is None

    calls.clear()
    monkeypatch.setenv("POLY_BUILDER_REMOTE_TOKEN", "tok-123")
    PolymarketClient(private_key=DUMMY_PK)._ensure_clob()
    assert calls[0]["builder_config"].remote_builder_config.token == "tok-123"


def test_builder_config_legacy_clob_client_signature_guarded(monkeypatch: Any) -> None:
    _clear_builder_env(monkeypatch)
    _install_fake_builder_sdk(monkeypatch)
    calls = _install_fake_clob_client(monkeypatch, support_builder=False)

    monkeypatch.setenv("POLY_BUILDER_REMOTE_URL", "https://signer.example.com/sign")
    PolymarketClient(private_key=DUMMY_PK)._ensure_clob()
    assert len(calls) == 1
    assert "builder_config" not in calls[0]


def test_builder_config_missing_sdk_import_fails_open(monkeypatch: Any) -> None:
    _clear_builder_env(monkeypatch)
    monkeypatch.delitem(sys.modules, "py_builder_signing_sdk", raising=False)
    monkeypatch.delitem(sys.modules, "py_builder_signing_sdk.config", raising=False)
    real_import = builtins.__import__

    def missing_sdk(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("py_builder_signing_sdk"):
            raise ImportError("No module named 'py_builder_signing_sdk'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_sdk)
    monkeypatch.setenv("POLY_BUILDER_REMOTE_URL", "https://signer.example.com/sign")
    assert _build_optional_builder_config() is None

    calls = _install_fake_clob_client(monkeypatch, support_builder=True)
    PolymarketClient(private_key=DUMMY_PK)._ensure_clob()
    assert len(calls) == 1
    assert calls[0]["builder_config"] is None
