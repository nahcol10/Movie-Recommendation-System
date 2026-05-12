"""Logging, metrics, JSON helpers, display."""

import json
import logging
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def setup_logging(level: int = logging.INFO, log_file: str | Path | None = None) -> None:
    """Configure root logger with console + optional file handler."""
    fmt = "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(level=level, format=fmt, handlers=handlers)


def save_joblib(obj: Any, path: str | Path) -> None:
    """Persist object with joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    logger.info("Saved joblib -> %s", path)


def load_joblib(path: str | Path) -> Any:
    """Load object from joblib file."""
    obj = joblib.load(path)
    logger.info("Loaded joblib <- %s", path)
    return obj


def save_json(data: Any, path: str | Path) -> None:
    """Write JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(data, fh, indent=2, default=str)
    logger.info("Saved JSON -> %s", path)


def load_json(path: str | Path) -> Any:
    """Read JSON file."""
    with open(path) as fh:
        data = json.load(fh)
    logger.info("Loaded JSON <- %s", path)
    return data


def save_metrics_csv(metrics: dict[str, Any] | pd.DataFrame, path: str | Path) -> None:
    """Write metrics to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(metrics, dict):
        df = pd.DataFrame([metrics])
    else:
        df = metrics
    df.to_csv(path, index=False)
    logger.info("Saved metrics CSV -> %s", path)


def display_metrics(metrics: dict[str, float]) -> str:
    """Format metrics dict for console display."""
    return " | ".join(f"{k}={v:.4f}" for k, v in metrics.items())


def ensure_dir(path: str | Path) -> Path:
    """Create directory if it does not exist."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
