"""YAML loader and Settings class with property access."""

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "config.yaml"


class Settings:
    """Read-only access to config values via dotted attribute paths."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self._cfg = cfg

    def get(self, dotted: str, default: Any = None) -> Any:
        """Retrieve a nested value using dot notation (e.g. 'split.test_size')."""
        node = self._cfg
        for key in dotted.split("."):
            if isinstance(node, dict) and key in node:
                node = node[key]
            else:
                return default
        return node

    @property
    def raw(self) -> dict[str, Any]:
        return self._cfg

    def __repr__(self) -> str:
        return f"Settings(keys={list(self._cfg.keys())})"


def load_settings(path: str | Path | None = None) -> Settings:
    """Load YAML config and return a Settings instance."""
    path = Path(path) if path else _DEFAULT_CONFIG
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    logger.info("Loaded config from %s", path)
    return Settings(cfg)
