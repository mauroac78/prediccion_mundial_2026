"""
Mide el efecto del factor de importancia del partido sobre el único partido de
la muestra donde aplica con fuerza: el 3er puesto Francia 4-6 Inglaterra.

Compara la predicción SIN importancia (normal) vs CON importancia (third_place),
reportando RPS 1X2, log-loss del marcador exacto y P(over 3.5). El resultado
real fue: ganó Inglaterra (visitante), 10 goles.

Uso: PYTHONPATH=. python scripts/compare_importance.py
"""
from __future__ import annotations

import numpy as np

from src.config import load_config
from src.evaluate import select_and_evaluate
from src.predict import predict_match

# Resultado real del 3er puesto (Sofascore): Francia 4 - 6 Inglaterra.
HOME, AWAY = "FRA", "ENG"
REAL_HG, REAL_AG = 4, 6
REAL_OUTCOME = 2  # 1=local, 0/X=empate, 2=visitante -> ganó ENG (visitante)


def rps_1x2(p_home: float, p_draw: float, p_away: float, outcome: int) -> float:
    p = [p_home, p_draw, p_away]
    obs = [0, 0, 0]
    obs[{1: 0, 0: 1, 2: 2}[outcome]] = 1
    cp, co = np.cumsum(p), np.cumsum(obs)
    return float(np.sum((cp - co) ** 2) / (len(p) - 1))


def logloss_score(mat: np.ndarray, hg: int, ag: int) -> float:
    return float(-np.log(max(mat[hg, ag], 1e-12)))


def report(tag: str, pred: dict) -> None:
    mat = pred["score_matrix"]
    rps = rps_1x2(pred["p_home_win"], pred["p_draw"], pred["p_away_win"], REAL_OUTCOME)
    ll = logloss_score(mat, REAL_HG, REAL_AG)
    over35 = pred["over_under"][3.5]
    eg_h, eg_a = pred["expected_goals_home"], pred["expected_goals_away"]
    print(f"\n[{tag}]")
    print(f"  1X2:  FRA {pred['p_home_win']:.1%}  X {pred['p_draw']:.1%}  ENG {pred['p_away_win']:.1%}")
    print(f"  Goles esperados: FRA {eg_h:.2f} - {eg_a:.2f} ENG   (total {eg_h+eg_a:.2f})")
    print(f"  P(over 3.5): {over35:.1%}   P(marcador 4-6): {mat[REAL_HG, REAL_AG]:.4%}")
    print(f"  RPS 1X2: {rps:.3f}   log-loss marcador exacto: {ll:.2f}")


def main() -> None:
    cfg = load_config()
    print(f"Ajustando el mejor modelo (signal.mode={cfg.signal.mode})...")
    rep = select_and_evaluate(cfg)
    model = rep["model"]
    print(f"Real: Francia 4 - 6 Inglaterra (ganó Inglaterra, 10 goles).")

    pred_normal = predict_match(cfg, HOME, AWAY, model, knockout=True, importance="normal")
    pred_tp = predict_match(cfg, HOME, AWAY, model, knockout=True, importance="third_place")
    report("SIN importancia (normal)", pred_normal)
    report("CON importancia (third_place)", pred_tp)

    r0 = rps_1x2(pred_normal["p_home_win"], pred_normal["p_draw"], pred_normal["p_away_win"], REAL_OUTCOME)
    r1 = rps_1x2(pred_tp["p_home_win"], pred_tp["p_draw"], pred_tp["p_away_win"], REAL_OUTCOME)
    l0 = logloss_score(pred_normal["score_matrix"], REAL_HG, REAL_AG)
    l1 = logloss_score(pred_tp["score_matrix"], REAL_HG, REAL_AG)
    print(f"\n=== Efecto del factor de importancia en el 3er puesto ===")
    print(f"  RPS 1X2:            {r0:.3f} -> {r1:.3f}   ({(r1-r0)/r0:+.0%})")
    print(f"  log-loss marcador:  {l0:.2f} -> {l1:.2f}   ({(l1-l0)/l0:+.0%})")


if __name__ == "__main__":
    main()
