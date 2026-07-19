"""
Monte Carlo del cuadro completo del Mundial 2026: desde la ronda actual hasta
la final. Para cada simulación resuelve partido a partido (respetando los ya
jugados) con knockout.simulate_knockout, y agrega:
  - probabilidad de cada selección de llegar a cuartos/semis/final
  - probabilidad de salir campeón
  - la final más probable

CLI: python -m src.simulate_bracket [--n-simulations N]
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from src.bracket import fixed_winners, load_bracket
from src.config import Config
from src.dixon_coles import DixonColesModel, apply_injuries_to_model
from src.features import load_injuries
from src.knockout import prepare_knockout, simulate_from_prepared


def simulate_bracket(cfg: Config, model: DixonColesModel, n_simulations: int | None = None,
                      rng: np.random.Generator | None = None) -> dict:
    bracket = load_bracket(cfg)
    n_sim = n_simulations or cfg.simulation.n_simulations
    rng = rng or np.random.default_rng(cfg.seed)

    ordered_ids = bracket.ordered_ids()
    fixed = fixed_winners(bracket)
    final_round = bracket.rounds_order[-1]
    final_match_id = next(m.id for m in bracket.matches.values() if m.round == final_round)

    teams_all: set[str] = set()
    for m in bracket.matches.values():
        if m.home:
            teams_all.add(m.home)
        if m.away:
            teams_all.add(m.away)

    reach_counts = {t: {rnd: 0 for rnd in bracket.rounds_order} for t in teams_all}
    champion_counts = {t: 0 for t in teams_all}
    final_pair_counts: Counter = Counter()
    decided_by_counts: Counter = Counter()

    # Cachea la parte determinística (matriz de marcador, tasas de prórroga,
    # prob. de penales) por cruce: los octavos son el mismo cruce en las
    # 100.000 simulaciones, y muchos cruces de rondas siguientes también se
    # repiten. Solo el sorteo (simulate_from_prepared) varía por simulación.
    prep_cache: dict[tuple, "object"] = {}
    injuries = load_injuries(cfg)  # se carga una sola vez, no en cada partido/simulación

    for _ in range(n_sim):
        winners = dict(fixed)
        for mid in ordered_ids:
            m = bracket.matches[mid]
            home, away = bracket.resolve_participants(mid, winners)
            reach_counts[home][m.round] += 1
            reach_counts[away][m.round] += 1

            if mid in fixed:
                continue

            atk_h, atk_a, def_h, def_a = apply_injuries_to_model(model, home, away, mid, cfg, injuries)
            key = (home, away, m.neutral, atk_h, atk_a, def_h, def_a)
            prep = prep_cache.get(key)
            if prep is None:
                prep = prepare_knockout(model, home, away, cfg, neutral=m.neutral,
                                         atk_mult_home=atk_h, atk_mult_away=atk_a,
                                         def_mult_home=def_h, def_mult_away=def_a)
                prep_cache[key] = prep

            result = simulate_from_prepared(prep, home, away, rng)
            winners[mid] = result["winner"]
            decided_by_counts[result["decided_by"]] += 1

        champion = winners[final_match_id]
        champion_counts[champion] += 1
        home_f, away_f = bracket.resolve_participants(final_match_id, winners)
        final_pair_counts[tuple(sorted([home_f, away_f]))] += 1

    rows = []
    for t in teams_all:
        row = {"team": t}
        for rnd in bracket.rounds_order:
            row[f"p_reach_{rnd}"] = reach_counts[t][rnd] / n_sim
        row["p_champion"] = champion_counts[t] / n_sim
        rows.append(row)
    team_probs = pd.DataFrame(rows).sort_values("p_champion", ascending=False).reset_index(drop=True)

    most_likely_final = final_pair_counts.most_common(1)[0] if final_pair_counts else None
    final_table = pd.DataFrame(
        [{"team_a": p[0], "team_b": p[1], "probability": c / n_sim} for p, c in final_pair_counts.most_common(10)]
    )

    return {
        "team_probabilities": team_probs,
        "most_likely_final": most_likely_final,
        "final_matchup_table": final_table,
        "decided_by_counts": dict(decided_by_counts),
        "n_simulations": n_sim,
    }


def main() -> None:
    import argparse

    from src.config import load_config, resolve_path
    from src.evaluate import select_and_evaluate

    parser = argparse.ArgumentParser(description="Monte Carlo del cuadro del Mundial 2026.")
    parser.add_argument("--n-simulations", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config()
    print("Seleccionando el mejor modelo (ver src.evaluate para el detalle del backtest)...")
    report = select_and_evaluate(cfg)
    model = report["model"]
    print(f"Modelo elegido: dixon_coles_decay (xi={report['xi']:.5f}, rho={report['rho']:.3f})")
    print(report["backtest_summary"].to_string(index=False))

    n_sim = args.n_simulations or cfg.simulation.n_simulations
    print(f"\nCorriendo Monte Carlo del cuadro completo ({n_sim} simulaciones)...")
    sim = simulate_bracket(cfg, model, n_simulations=n_sim)

    print("\n=== Probabilidad de avance por selección ===")
    print(sim["team_probabilities"].to_string(index=False))

    if sim["most_likely_final"]:
        pair, count = sim["most_likely_final"]
        prob = count / sim["n_simulations"]
        print(f"\nFinal más probable: {pair[0]} vs {pair[1]} ({prob:.1%} de las simulaciones)")

    print("\nCómo se decidieron los partidos simulados (90'/prórroga/penales):")
    print(sim["decided_by_counts"])

    out_dir = resolve_path(cfg.output.export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg.output.get("csv_export", True):
        sim["team_probabilities"].to_csv(out_dir / "bracket_simulation.csv", index=False)
        sim["final_matchup_table"].to_csv(out_dir / "final_matchup_probabilities.csv", index=False)
        print(f"\nExportado: {out_dir / 'bracket_simulation.csv'}")
        print(f"Exportado: {out_dir / 'final_matchup_probabilities.csv'}")


if __name__ == "__main__":
    main()
