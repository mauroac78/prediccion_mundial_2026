"""
Factor de importancia del partido.

El Dixon-Coles mide FUERZA (ataque/defensa) pero no CONTEXTO: no sabe si un
partido "importa". Un partido por el 3er puesto, o un grupo ya definido, son
intrascendentes -> defensas relajadas (muchos más goles) y favoritismo aplanado
(cualquiera gana). Este módulo traduce un "nivel de importancia" en dos números
que ajustan las tasas lambda (local) y mu (visitante) antes de armar la matriz
de marcador:

  - goal_rate_mult      : multiplica ambas tasas (sube el total de goles).
  - favoritism_compress : encoge la diferencia entre lambda y mu moviéndolas
                          hacia su media geométrica (aplana el favoritismo).

Los parámetros por nivel viven en config.yaml (match_importance.levels); acá
solo está la lógica, testeable y sin hardcodear valores.
"""
from __future__ import annotations

import numpy as np

from src.config import Config

_DEFAULT = (1.0, 0.0)  # (goal_rate_mult, favoritism_compress) para "normal"


def factors_for_level(cfg: Config, level: str | None) -> tuple[float, float]:
    """Devuelve (goal_rate_mult, favoritism_compress) para un nivel de
    importancia. Nivel desconocido o feature apagada -> sin efecto (1.0, 0.0)."""
    mi = cfg.get("match_importance") if isinstance(cfg, dict) else None
    if not mi or not mi.get("enabled", False) or not level:
        return _DEFAULT
    lvl = mi.get("levels", {}).get(level)
    if not lvl:
        return _DEFAULT
    return float(lvl.get("goal_rate_mult", 1.0)), float(lvl.get("favoritism_compress", 0.0))


def level_for_round(cfg: Config, round_name: str | None) -> str:
    """Mapea la ronda del bracket (o contexto) al nivel de importancia. Lo no
    listado en config -> 'normal'."""
    mi = cfg.get("match_importance") if isinstance(cfg, dict) else None
    if not mi or not round_name:
        return "normal"
    return mi.get("round_levels", {}).get(round_name, "normal")


def apply_importance(lam: float, mu: float, goal_rate_mult: float,
                     favoritism_compress: float) -> tuple[float, float]:
    """Ajusta las tasas (lam, mu) por importancia. Primero comprime el
    favoritismo (acerca ambas tasas en escala log a su media), después escala
    el total de goles. Con (1.0, 0.0) devuelve (lam, mu) intactas."""
    if favoritism_compress <= 0.0 and goal_rate_mult == 1.0:
        return lam, mu
    log_lam, log_mu = np.log(max(lam, 1e-9)), np.log(max(mu, 1e-9))
    m = 0.5 * (log_lam + log_mu)
    c = float(np.clip(favoritism_compress, 0.0, 1.0))
    log_lam = m + (1.0 - c) * (log_lam - m)
    log_mu = m + (1.0 - c) * (log_mu - m)
    return float(np.exp(log_lam) * goal_rate_mult), float(np.exp(log_mu) * goal_rate_mult)
