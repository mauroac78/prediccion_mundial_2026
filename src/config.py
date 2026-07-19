"""Carga de config.yaml con acceso por atributo y resolución de rutas."""
from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Config(dict):
    """Dict con acceso por atributo (config.model.xi_decay en vez de config["model"]["xi_decay"])."""

    def __getattr__(self, name):
        try:
            value = self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc
        return Config(value) if isinstance(value, dict) else value


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else PROJECT_ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return Config(raw)


def resolve_path(relative: str | Path) -> Path:
    """Resuelve una ruta del config.yaml relativa a la raíz del proyecto."""
    p = Path(relative)
    return p if p.is_absolute() else PROJECT_ROOT / p
