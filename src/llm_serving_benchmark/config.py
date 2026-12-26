"""Runtime configuration loaded from environment variables.

Keeping configuration in a single frozen dataclass avoids hidden global state
and makes it trivial to override endpoints and timeouts during tests or Docker runs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    """Service configuration for the FastAPI wrapper around Ollama."""

    ollama_base_url: str = "http://127.0.0.1:11434"
    request_timeout_s: float = 600.0
    connect_timeout_s: float = 10.0
    default_keep_alive: str = "10m"

    @classmethod
    def from_env(cls) -> "Settings":
        """Build Settings from environment variables so container deployments need no code edits."""
        return cls(
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/"),
            request_timeout_s=float(os.getenv("OLLAMA_REQUEST_TIMEOUT_S", "600")),
            connect_timeout_s=float(os.getenv("OLLAMA_CONNECT_TIMEOUT_S", "10")),
            default_keep_alive=os.getenv("OLLAMA_KEEP_ALIVE", "10m"),
        )
