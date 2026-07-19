"""
Núcleo Dixon-Coles (Poisson bivariante con corrección rho de marcadores bajos)
ajustado por máxima verosimilitud ponderada con decaimiento temporal.

Parametrización log-lineal:
    log(lambda_home) = attack[home] + defense[away] + gamma * is_home_adv + home_adv_extra
    log(mu_away)      = attack[away] + defense[home]

Identificabilidad: sum(attack) = 0 (si no, attack += c y defense -= c deja la
verosimilitud invariante). xi (decaimiento) y rho (corrección marcadores bajos)
son hiperparámetros fijos para cada llamada a `fit`; el rastreo/elección de
xi y rho por validación cruzada vive en evaluate.py, no acá.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

from src.config import Config
from src.features import compute_time_weights, injury_multipliers, load_injuries


def tau(x: np.ndarray, y: np.ndarray, lam: np.ndarray, mu: np.ndarray, rho: float) -> np.ndarray:
    """Corrección Dixon-Coles para las celdas de marcador bajo (0-0,1-0,0-1,1-1)."""
    out = np.ones_like(lam, dtype=float)
    c00 = (x == 0) & (y == 0)
    c10 = (x == 1) & (y == 0)
    c01 = (x == 0) & (y == 1)
    c11 = (x == 1) & (y == 1)
    out = np.where(c00, 1 - lam * mu * rho, out)
    out = np.where(c10, 1 + lam * rho, out)
    out = np.where(c01, 1 + mu * rho, out)
    out = np.where(c11, 1 - rho, out)
    return np.clip(out, 1e-8, None)


def _poisson_logpmf_continuous(x: np.ndarray, rate: np.ndarray) -> np.ndarray:
    """log-pmf de Poisson generalizada a x>=0 real vía Gamma(x+1) (para poder
    ajustar sobre xG, que no es entero)."""
    rate = np.clip(rate, 1e-10, None)
    return x * np.log(rate) - rate - gammaln(x + 1)


@dataclass
class DixonColesModel:
    teams: list[str]
    attack: dict[str, float]
    defense: dict[str, float]
    gamma: float
    rho: float
    xi: float
    home_adv_overrides: dict[str, float] = field(default_factory=dict)
    max_goals: int = 10

    def rates(self, home: str, away: str, neutral: bool = True) -> tuple[float, float]:
        atk_h = self.attack.get(home, 0.0)
        atk_a = self.attack.get(away, 0.0)
        def_h = self.defense.get(home, 0.0)
        def_a = self.defense.get(away, 0.0)
        extra = 0.0 if neutral else self.home_adv_overrides.get(home, 0.0)
        home_ind = 0.0 if neutral else 1.0
        lam = np.exp(atk_h + def_a + self.gamma * home_ind + extra)
        mu = np.exp(atk_a + def_h)
        # Con muestras chicas (ej. folds de CV con pocos partidos por selección)
        # el MLE puede empujar ataque/defensa a valores extremos y disparar lam/mu
        # más allá de lo que max_goals puede representar, dejando la matriz
        # truncada con masa ~0 (0/0 al normalizar). Tope generoso muy por encima
        # de cualquier tasa de gol real de fútbol.
        cap = max(1.0, self.max_goals - 1.5)
        lam = float(np.clip(lam, 1e-6, cap))
        mu = float(np.clip(mu, 1e-6, cap))
        return lam, mu

    def score_matrix(self, home: str, away: str, neutral: bool = True,
                      atk_mult_home: float = 1.0, atk_mult_away: float = 1.0,
                      def_mult_home: float = 1.0, def_mult_away: float = 1.0,
                      imp_goal_mult: float = 1.0, imp_compress: float = 0.0) -> np.ndarray:
        """P[i, j] = P(local anota i, visitante anota j), normalizada.

        imp_goal_mult / imp_compress: factor de importancia del partido (ver
        src.importance). Por default (1.0, 0.0) no tienen efecto."""
        lam, mu = self.rates(home, away, neutral)
        lam *= atk_mult_home * def_mult_away
        mu *= atk_mult_away * def_mult_home
        if imp_goal_mult != 1.0 or imp_compress > 0.0:
            from src.importance import apply_importance
            lam, mu = apply_importance(lam, mu, imp_goal_mult, imp_compress)

        n = self.max_goals + 1
        i = np.arange(n)
        p_home = np.exp(_poisson_logpmf_continuous(i.astype(float), lam))
        p_away = np.exp(_poisson_logpmf_continuous(i.astype(float), mu))
        mat = np.outer(p_home, p_away)

        ii, jj = np.meshgrid(i, i, indexing="ij")
        lam_arr = np.full_like(mat, lam)
        mu_arr = np.full_like(mat, mu)
        mat = mat * tau(ii, jj, lam_arr, mu_arr, self.rho)
        mat = np.clip(mat, 0, None)
        mat /= mat.sum()
        return mat


def outcome_probs(mat: np.ndarray) -> tuple[float, float, float]:
    """P(home), P(draw), P(away) a partir de una matriz de marcador P[i,j]."""
    home = float(np.tril(mat, -1).sum())
    draw = float(np.trace(mat))
    away = float(np.triu(mat, 1).sum())
    return home, draw, away


def _unpack(theta: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray, float]:
    attack_free = theta[: n - 1]
    attack_last = -attack_free.sum()
    attack = np.concatenate([attack_free, [attack_last]])
    defense = theta[n - 1: n - 1 + n]
    gamma = theta[-1]
    return attack, defense, gamma


def _neg_log_likelihood(theta: np.ndarray, home_idx, away_idx, y_h, y_a,
                        weights, is_home_adv, home_adv_extra, rho: float, n: int,
                        lam_reg: float = 0.0) -> float:
    attack, defense, gamma = _unpack(theta, n)
    log_lam = attack[home_idx] + defense[away_idx] + gamma * is_home_adv + home_adv_extra
    log_mu = attack[away_idx] + defense[home_idx]
    lam = np.exp(log_lam)
    mu = np.exp(log_mu)

    ll_h = _poisson_logpmf_continuous(y_h, lam)
    ll_a = _poisson_logpmf_continuous(y_a, mu)
    log_tau = np.log(tau(np.round(y_h), np.round(y_a), lam, mu, rho))

    ll = weights * (ll_h + ll_a + log_tau)
    # Regularización L2 (ridge / prior gaussiano centrado en 0) sobre ataque y
    # defensa: encoge los ratings extremos hacia la media, para que una
    # selección con pocos partidos fáciles no pueda quedar con la mejor defensa
    # del torneo. gamma (localía) NO se penaliza. lam_reg se escala por la suma
    # de pesos para que su efecto sea comparable entre folds de distinto tamaño.
    penalty = lam_reg * weights.sum() * (float(attack @ attack) + float(defense @ defense))
    return -ll.sum() + penalty


def fit(train_df: pd.DataFrame, cfg: Config, xi: float, rho: float,
        lam_reg: float = 0.0, as_of: pd.Timestamp | None = None) -> DixonColesModel:
    """Ajusta attack/defense/gamma por máxima verosimilitud ponderada, con
    xi (decaimiento), rho (corrección marcadores bajos) y lam_reg
    (regularización L2 de ataque/defensa) fijos."""
    df = train_df.copy()
    as_of = as_of or df["date"].max()
    weights = compute_time_weights(df["date"], as_of, xi)

    teams = sorted(set(df["home"]) | set(df["away"]))
    n = len(teams)
    idx = {t: k for k, t in enumerate(teams)}
    home_idx = df["home"].map(idx).to_numpy()
    away_idx = df["away"].map(idx).to_numpy()
    y_h = df["home_target"].to_numpy(dtype=float)
    y_a = df["away_target"].to_numpy(dtype=float)
    is_home_adv = df["is_home_adv"].to_numpy(dtype=float)
    home_adv_extra = df["home_adv_extra"].to_numpy(dtype=float)

    theta0 = np.zeros(2 * n)  # (n-1) attack libres + n defense + gamma = 2n
    bounds = [(-6, 6)] * (n - 1) + [(-6, 6)] * n + [(-3, 3)]

    res = minimize(
        _neg_log_likelihood, theta0,
        args=(home_idx, away_idx, y_h, y_a, weights, is_home_adv, home_adv_extra, rho, n, lam_reg),
        method="L-BFGS-B", bounds=bounds,
        options={"maxiter": 500, "ftol": 1e-10},
    )
    attack, defense, gamma = _unpack(res.x, n)

    return DixonColesModel(
        teams=teams,
        attack=dict(zip(teams, attack)),
        defense=dict(zip(teams, defense)),
        gamma=float(gamma),
        rho=rho,
        xi=xi,
        home_adv_overrides=cfg.model.home_advantage.get("overrides", {}),
        max_goals=cfg.model.max_goals,
    )


def apply_injuries_to_model(model: DixonColesModel, home: str, away: str,
                             match_id: str, cfg: Config,
                             injuries: pd.DataFrame | None = None) -> tuple[float, float, float, float]:
    """Devuelve (atk_mult_home, atk_mult_away, def_mult_home, def_mult_away)
    a partir de data/injuries.csv, para pasarle a score_matrix().

    Pasar `injuries` (ya cargado con features.load_injuries) evita releer el
    CSV en cada llamada -> importante en el Monte Carlo, que llama a esta
    función miles de veces."""
    if injuries is None:
        injuries = load_injuries(cfg)
    atk_h, def_h = injury_multipliers(home, match_id, injuries)
    atk_a, def_a = injury_multipliers(away, match_id, injuries)
    return atk_h, atk_a, def_h, def_a
