"""
Modelos baseline para comparar contra Dixon-Coles-con-decaimiento por RPS:

1. Poisson simple sin decaimiento: el mismo núcleo Dixon-Coles pero con
   xi=0 (sin pesos temporales) y rho=0 (sin corrección de marcadores bajos).
   Es el modelo clásico de Maher (1982): ataque/defensa independientes.
2. Elo / pi-ratings: rating único por selección actualizado partido a partido
   (walk-forward) según el margen de gol, mapeado a P(1X2) vía un logit
   ordinal con escala y umbrales ajustados por MLE. No produce distribución
   de marcador, así que solo se compara contra DC-decay en RPS de 1X2.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.config import Config
from src.dixon_coles import DixonColesModel
from src.dixon_coles import fit as fit_dixon_coles


def fit_poisson_simple(train_df: pd.DataFrame, cfg: Config,
                        as_of: pd.Timestamp | None = None) -> DixonColesModel:
    """Baseline 1: Dixon-Coles con xi=0 (sin decaimiento) y rho=0 (sin
    corrección de marcadores bajos) -> Poisson attack/defense clásico."""
    return fit_dixon_coles(train_df, cfg, xi=0.0, rho=0.0, as_of=as_of)


# --- Elo / pi-ratings -------------------------------------------------------

K_BASE = 20.0  # K-factor base, convención estándar de World Football Elo


def _margin_multiplier(goal_diff: int) -> float:
    d = abs(goal_diff)
    if d <= 1:
        return 1.0
    if d == 2:
        return 1.5
    return (11 + d) / 8.0


@dataclass
class EloModel:
    ratings: dict[str, float]
    scale: float
    c1: float
    c2: float
    home_adv: float

    def match_probs(self, home: str, away: str, neutral: bool) -> tuple[float, float, float]:
        diff = self.ratings.get(home, 1500.0) - self.ratings.get(away, 1500.0)
        if not neutral:
            diff += self.home_adv
        z = self.scale * diff
        p_away = _sigmoid(self.c1 - z)
        p_draw_or_less = _sigmoid(self.c2 - z)
        p_draw = max(p_draw_or_less - p_away, 0.0)
        p_home = max(1 - p_draw_or_less, 0.0)
        total = p_home + p_draw + p_away
        return p_home / total, p_draw / total, p_away / total


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _run_elo_walkforward(df: pd.DataFrame) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """Recorre los partidos en orden cronológico actualizando Elo, y guarda
    (diferencia de rating pre-partido, flag neutral, resultado) para calibrar
    después la escala/umbrales del logit ordinal."""
    ratings: dict[str, float] = {}
    diffs, neutrals, outcomes = [], [], []

    for _, row in df.sort_values("date").iterrows():
        h, a = row["home"], row["away"]
        rh, ra = ratings.get(h, 1500.0), ratings.get(a, 1500.0)
        diffs.append(rh - ra)
        neutrals.append(bool(row["neutral"]))

        gh, ga = row["home_goals"], row["away_goals"]
        if gh > ga:
            outcome, s = 2, 1.0
        elif gh == ga:
            outcome, s = 1, 0.5
        else:
            outcome, s = 0, 0.0
        outcomes.append(outcome)

        we = 1.0 / (1.0 + 10 ** (-(rh - ra) / 400.0))
        k = K_BASE * _margin_multiplier(gh - ga)
        delta = k * (s - we)
        ratings[h] = rh + delta
        ratings[a] = ra - delta

    return ratings, np.array(diffs), np.array(neutrals), np.array(outcomes)


def _neg_log_lik_ordinal(params, diffs, neutrals, outcomes) -> float:
    scale, c1, c2, home_adv = params
    if c1 >= c2:
        return 1e6
    z = scale * (diffs + home_adv * neutrals)
    p_away = _sigmoid(c1 - z)
    p_draw_or_less = _sigmoid(c2 - z)
    p_draw = np.clip(p_draw_or_less - p_away, 1e-10, None)
    p_home = np.clip(1 - p_draw_or_less, 1e-10, None)
    p_away = np.clip(p_away, 1e-10, None)

    ll = np.where(outcomes == 0, np.log(p_away),
         np.where(outcomes == 1, np.log(p_draw), np.log(p_home)))
    return -ll.sum()


def fit_elo(train_df: pd.DataFrame, cfg: Config) -> EloModel:
    ratings, diffs, neutrals, outcomes = _run_elo_walkforward(train_df)

    x0 = np.array([1 / 400.0, -0.35, 0.35, 60.0])
    bounds = [(1e-5, 0.05), (-3, 0), (0, 3), (0, 200)]
    res = minimize(_neg_log_lik_ordinal, x0, args=(diffs, neutrals, outcomes),
                    method="L-BFGS-B", bounds=bounds)
    scale, c1, c2, home_adv = res.x
    return EloModel(ratings=ratings, scale=scale, c1=c1, c2=c2, home_adv=home_adv)
