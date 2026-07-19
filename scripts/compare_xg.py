"""
Compara el modelo ajustado sobre GOLES vs sobre BLEND (mezcla goles/xG) usando
el mismo backtest walk-forward. Mide si incorporar el xG de Sofascore baja el
RPS fuera de muestra. Requiere haber corrido antes:
    python -m src.fetch_xg_sofascore --merge

Uso: python scripts/compare_xg.py
"""
from __future__ import annotations

import pandas as pd

from src.config import load_config
from src.evaluate import select_and_evaluate

pd.set_option("display.width", 120)


def run_mode(cfg, mode, blend_w=None):
    cfg = dict(cfg)  # copia superficial
    cfg["signal"] = dict(cfg["signal"])
    cfg["signal"]["mode"] = mode
    if blend_w is not None:
        cfg["signal"]["blend_weight_xg"] = blend_w
    from src.config import Config
    rep = select_and_evaluate(Config(cfg))
    row = rep["backtest_summary"]
    dc = row[row["model"] == "dixon_coles_decay"].iloc[0]
    label = mode if blend_w is None else f"{mode}(w={blend_w})"
    return {"señal": label, "xi": rep["xi"], "rho": rep["rho"],
            "rps_1x2": dc["rps_1x2"], "logloss_1x2": dc["logloss_1x2"],
            "logloss_score": dc["logloss_score"], "n_test": rep["n_test"]}


def main():
    cfg = load_config()
    matches = pd.read_parquet("data/cache/matches.parquet")
    con_xg = matches["home_xg"].notna().sum()
    print(f"Partidos en cache: {len(matches)} | con xG real: {con_xg} "
          f"({100*con_xg/len(matches):.0f}%)\n")

    results = []
    for mode, w in [("goals", None), ("blend", 0.6), ("blend", 0.8)]:
        print(f"Ajustando y evaluando señal = {mode} {w or ''}...")
        results.append(run_mode(cfg, mode, w))

    tab = pd.DataFrame(results)
    print("\n=== Comparación (mismo backtest, menor RPS = mejor) ===")
    print(tab.to_string(index=False))

    best = tab.sort_values("rps_1x2").iloc[0]
    base = tab[tab["señal"] == "goals"].iloc[0]
    delta = (base["rps_1x2"] - best["rps_1x2"]) / base["rps_1x2"] * 100
    print(f"\nMejor señal: {best['señal']} (RPS {best['rps_1x2']:.4f})")
    if best["señal"] != "goals":
        print(f"Mejora vs goles solos: {delta:.1f}% menos RPS.")
    else:
        print("El xG no mejoró el RPS en este backtest.")


if __name__ == "__main__":
    main()
