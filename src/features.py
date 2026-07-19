"""
Construye la tabla de entrenamiento a partir del historial de partidos:
señal goles/xG/mezcla, pesos de decaimiento temporal, e indicador de localía.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import Config, resolve_path


def build_signal(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Agrega home_target/away_target: el valor que el modelo trata como
    'goles esperados observados' según signal.mode (xg | goals | blend)."""
    df = df.copy()
    mode = cfg.signal.mode
    if mode == "goals":
        df["home_target"] = df["home_goals"].astype(float)
        df["away_target"] = df["away_goals"].astype(float)
    elif mode == "xg":
        df["home_target"] = df["home_xg"].astype(float)
        df["away_target"] = df["away_xg"].astype(float)
    elif mode == "blend":
        w = float(cfg.signal.blend_weight_xg)
        df["home_target"] = w * df["home_xg"].fillna(df["home_goals"]) + (1 - w) * df["home_goals"]
        df["away_target"] = w * df["away_xg"].fillna(df["away_goals"]) + (1 - w) * df["away_goals"]
    else:
        raise ValueError(f"signal.mode inválido: {mode!r} (usar xg | goals | blend)")

    # Nunca dejar el target por debajo de 0 (xG con ruido podría, en teoría, venir sucio).
    df["home_target"] = df["home_target"].clip(lower=0.0)
    df["away_target"] = df["away_target"].clip(lower=0.0)
    return df


def compute_time_weights(dates: pd.Series, as_of: pd.Timestamp, xi: float) -> np.ndarray:
    """w_t = exp(-xi * dias_transcurridos). xi=0 => sin decaimiento (todos peso 1)."""
    days = (as_of - pd.to_datetime(dates)).dt.days.to_numpy(dtype=float)
    days = np.clip(days, a_min=0, a_max=None)  # partidos "futuros" respecto a as_of no deberían estar acá
    return np.exp(-xi * days)


def home_advantage_extra(df: pd.DataFrame, cfg: Config) -> np.ndarray:
    """Ventaja extra fija (no se fitea) para selecciones anfitrionas / altitud,
    definida en config.model.home_advantage.overrides. Se suma al log-rate del
    equipo local solo si el partido no es neutral."""
    overrides = cfg.model.home_advantage.get("overrides", {})
    extra = df["home"].map(overrides).fillna(0.0).to_numpy(dtype=float)
    is_home = (~df["neutral"].astype(bool)).to_numpy(dtype=float)
    return extra * is_home


def prepare_training_frame(raw: pd.DataFrame, cfg: Config, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """Pipeline completo: raw -> tabla lista para ajustar Dixon-Coles.

    No aplica todavía los pesos de decaimiento (eso depende de xi, que se
    tunea por validación) — deja la fecha y deja que dixon_coles.fit() llame
    a compute_time_weights con el xi elegido.
    """
    df = build_signal(raw, cfg)
    df["is_home_adv"] = (~df["neutral"].astype(bool)).astype(float)
    df["home_adv_extra"] = home_advantage_extra(df, cfg)
    df = df.sort_values("date").reset_index(drop=True)
    return df


def load_injuries(cfg: Config) -> pd.DataFrame:
    path = resolve_path(cfg.model.manual_adjustments_csv)
    if not path.exists():
        return pd.DataFrame(columns=["team", "match_id", "attack_multiplier",
                                      "defense_multiplier", "note"])
    df = pd.read_csv(path, comment="#")
    if df.empty:
        return df
    df["match_id"] = df["match_id"].fillna("")
    return df


def injury_multipliers(team: str, opponent_match_id: str, injuries: pd.DataFrame) -> tuple[float, float]:
    """Devuelve (attack_multiplier, defense_multiplier) combinados para una
    selección en un partido puntual (o en general si match_id está vacío)."""
    if injuries.empty:
        return 1.0, 1.0
    rows = injuries[injuries["team"] == team]
    if rows.empty:
        return 1.0, 1.0
    specific = rows[rows["match_id"] == opponent_match_id]
    general = rows[rows["match_id"] == ""]
    applicable = pd.concat([specific, general]).drop_duplicates()
    if applicable.empty:
        return 1.0, 1.0
    atk = float(applicable["attack_multiplier"].prod())
    dfn = float(applicable["defense_multiplier"].prod())
    return atk, dfn
