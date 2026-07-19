"""
Rondas eliminatorias: 90' (Dixon-Coles) + prórroga (tasa escalada) + penales
(sesgo leve por fuerza neta ataque-defensa). Expone tanto probabilidades
analíticas (para predict.py) como un simulador de un partido (para el Monte
Carlo del cuadro completo).

`prepare_knockout` separa el cálculo determinístico (matriz de marcador, tasas
de prórroga, probabilidad de penales) del sorteo aleatorio en sí
(`simulate_from_prepared`), para poder cachear la parte cara cuando el mismo
cruce se repite en muchas simulaciones del cuadro (p. ej. los octavos, que no
cambian de una simulación a otra).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import poisson

from src.config import Config
from src.dixon_coles import DixonColesModel, outcome_probs as _outcome_probs


def _et_matrix(lam_et: float, mu_et: float, max_goals: int) -> np.ndarray:
    n = max_goals + 1
    i = np.arange(n)
    p_home = poisson.pmf(i, lam_et)
    p_away = poisson.pmf(i, mu_et)
    mat = np.outer(p_home, p_away)
    return mat / mat.sum()


def penalty_win_prob(model: DixonColesModel, home: str, away: str, cfg: Config) -> float:
    net_home = model.attack.get(home, 0.0) - model.defense.get(home, 0.0)
    net_away = model.attack.get(away, 0.0) - model.defense.get(away, 0.0)
    net = net_home - net_away
    p = cfg.knockout.penalty_base_prob + cfg.knockout.penalty_strength_weight * net
    return float(np.clip(p, 0.05, 0.95))


@dataclass
class PreparedKnockout:
    mat90: np.ndarray
    cum90: np.ndarray  # cumsum de mat90.ravel(), precalculado para muestrear rápido
    n_goals: int        # mat90.shape[0]
    lam_et: float
    mu_et: float
    p_home_pens: float


def prepare_knockout(model: DixonColesModel, home: str, away: str, cfg: Config,
                      neutral: bool = True,
                      atk_mult_home: float = 1.0, atk_mult_away: float = 1.0,
                      def_mult_home: float = 1.0, def_mult_away: float = 1.0,
                      imp_goal_mult: float = 1.0, imp_compress: float = 0.0) -> PreparedKnockout:
    mat90 = model.score_matrix(home, away, neutral, atk_mult_home, atk_mult_away,
                                def_mult_home, def_mult_away, imp_goal_mult, imp_compress)
    lam, mu = model.rates(home, away, neutral)
    lam *= atk_mult_home * def_mult_away
    mu *= atk_mult_away * def_mult_home
    if imp_goal_mult != 1.0 or imp_compress > 0.0:
        from src.importance import apply_importance
        lam, mu = apply_importance(lam, mu, imp_goal_mult, imp_compress)
    scale = cfg.knockout.extra_time_rate_scale
    p_home_pens = penalty_win_prob(model, home, away, cfg)
    cum90 = np.cumsum(mat90.ravel())
    cum90[-1] = 1.0  # evita que errores de redondeo dejen huecos en el último bin
    return PreparedKnockout(mat90=mat90, cum90=cum90, n_goals=mat90.shape[0],
                             lam_et=lam * scale, mu_et=mu * scale, p_home_pens=p_home_pens)


def advance_probabilities_from_prepared(prep: PreparedKnockout) -> dict:
    p_home90, p_draw90, p_away90 = _outcome_probs(prep.mat90)
    mat_et = _et_matrix(prep.lam_et, prep.mu_et, max_goals=6)
    p_home_et, p_draw_et, p_away_et = _outcome_probs(mat_et)

    p_home_reaches_pens = p_draw90 * p_draw_et
    p_home_advances = p_home90 + p_draw90 * p_home_et + p_home_reaches_pens * prep.p_home_pens
    p_away_advances = 1.0 - p_home_advances

    return {
        "p_home_win_90": p_home90, "p_draw_90": p_draw90, "p_away_win_90": p_away90,
        "p_home_win_et": p_draw90 * p_home_et, "p_away_win_et": p_draw90 * p_away_et,
        "p_reaches_penalties": p_home_reaches_pens,
        "p_home_wins_penalties": p_home_reaches_pens * prep.p_home_pens,
        "p_away_wins_penalties": p_home_reaches_pens * (1 - prep.p_home_pens),
        "p_home_advances": p_home_advances,
        "p_away_advances": p_away_advances,
        "score_matrix_90": prep.mat90,
    }


def advance_probabilities(model: DixonColesModel, home: str, away: str, cfg: Config,
                           neutral: bool = True,
                           atk_mult_home: float = 1.0, atk_mult_away: float = 1.0,
                           def_mult_home: float = 1.0, def_mult_away: float = 1.0,
                           imp_goal_mult: float = 1.0, imp_compress: float = 0.0) -> dict:
    """Probabilidad de avanzar de `home`, descompuesta en 90' / prórroga / penales."""
    prep = prepare_knockout(model, home, away, cfg, neutral, atk_mult_home, atk_mult_away,
                             def_mult_home, def_mult_away, imp_goal_mult, imp_compress)
    return advance_probabilities_from_prepared(prep)


def simulate_from_prepared(prep: PreparedKnockout, home: str, away: str,
                            rng: np.random.Generator) -> dict:
    draw_idx = int(np.searchsorted(prep.cum90, rng.random(), side="right"))
    gh90, ga90 = divmod(draw_idx, prep.n_goals)

    if gh90 != ga90:
        winner = home if gh90 > ga90 else away
        return {"winner": winner, "decided_by": "90", "home_goals": int(gh90), "away_goals": int(ga90)}

    gh_et = rng.poisson(prep.lam_et)
    ga_et = rng.poisson(prep.mu_et)

    if gh_et != ga_et:
        winner = home if gh_et > ga_et else away
        return {"winner": winner, "decided_by": "et", "home_goals": int(gh90 + gh_et),
                "away_goals": int(ga90 + ga_et)}

    winner = home if rng.random() < prep.p_home_pens else away
    return {"winner": winner, "decided_by": "pen", "home_goals": int(gh90 + gh_et),
            "away_goals": int(ga90 + ga_et)}


def simulate_knockout(model: DixonColesModel, home: str, away: str, cfg: Config,
                       rng: np.random.Generator, neutral: bool = True,
                       atk_mult_home: float = 1.0, atk_mult_away: float = 1.0,
                       def_mult_home: float = 1.0, def_mult_away: float = 1.0) -> dict:
    """Simula un partido eliminatorio puntual (llamada suelta, sin caché;
    para el Monte Carlo del cuadro completo usar prepare_knockout +
    simulate_from_prepared con caché, ver simulate_bracket.py)."""
    prep = prepare_knockout(model, home, away, cfg, neutral, atk_mult_home, atk_mult_away,
                             def_mult_home, def_mult_away)
    return simulate_from_prepared(prep, home, away, rng)
