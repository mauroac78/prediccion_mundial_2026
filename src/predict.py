"""
Predicción de un partido puntual del Mundial 2026.

CLI: python -m src.predict --match "Francia-Paraguay"

Si el cruce aparece en data/bracket.yaml se usan su condición de localía
(neutral/no neutral) y los ajustes de data/injuries.csv asociados a ese
match_id; si no aparece (p. ej. un cruce hipotético que todavía no está
definido) se asume cancha neutral y se avisa por consola.
"""
from __future__ import annotations

import unicodedata

import numpy as np
import pandas as pd

from src.bracket import fixed_winners, load_bracket
from src.config import Config, load_config, resolve_path
from src.dixon_coles import DixonColesModel, apply_injuries_to_model
from src.evaluate import select_and_evaluate
from src.knockout import advance_probabilities
from src.countries import TEAM_NAMES


def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def _build_name_lookup() -> dict[str, str]:
    lookup = {}
    for code, name in TEAM_NAMES.items():
        lookup[_strip_accents(code.lower())] = code
        lookup[_strip_accents(name.lower())] = code
    return lookup


def resolve_team(token: str) -> str:
    lookup = _build_name_lookup()
    key = _strip_accents(token.strip().lower())
    if key in lookup:
        return lookup[key]
    raise ValueError(
        f"No reconozco la selección '{token}'. Usar el nombre en español "
        f"(ej. 'Francia') o el código de 3 letras (ej. 'FRA'). "
        f"Selecciones disponibles: {sorted(TEAM_NAMES.values())}"
    )


def parse_match_arg(match_arg: str) -> tuple[str, str]:
    sep = "-" if "-" in match_arg else (" vs " if " vs " in match_arg.lower() else None)
    if sep is None:
        raise ValueError("Formato esperado: 'Equipo1-Equipo2' (ej. 'Francia-Paraguay').")
    parts = match_arg.split(sep, 1) if sep == "-" else match_arg.lower().split(" vs ", 1)
    if len(parts) != 2:
        raise ValueError("Formato esperado: 'Equipo1-Equipo2' (ej. 'Francia-Paraguay').")
    return resolve_team(parts[0]), resolve_team(parts[1])


def find_bracket_context(cfg: Config, home: str, away: str) -> dict:
    """Busca el cruce (home, away) en bracket.yaml, resolviendo también los
    partidos definidos por home_from/away_from (cuartos en adelante) contra
    los ganadores ya conocidos -- no solo los partidos con equipos literales
    (octavos)."""
    bracket = load_bracket(cfg)
    winners = fixed_winners(bracket)
    for m in bracket.matches.values():
        try:
            resolved_home, resolved_away = bracket.resolve_participants(m.id, winners)
        except KeyError:
            continue  # ronda todavía no resoluble (ganador de una ronda previa sin jugar)
        if {resolved_home, resolved_away} == {home, away}:
            return {"match_id": m.id, "neutral": m.neutral, "round": m.round, "venue": m.venue}
    print(f"[predict] {home}-{away} no está en data/bracket.yaml (todavía no definido en el "
          f"cuadro, o cruce hipotético). Asumo cancha neutral.")
    return {"match_id": "", "neutral": True, "round": None, "venue": None}


def top_scorelines(mat: np.ndarray, n: int = 5) -> list[tuple[int, int, float]]:
    flat_idx = np.argsort(mat.ravel())[::-1][:n]
    return [(int(i // mat.shape[1]), int(i % mat.shape[1]), float(mat.ravel()[i])) for i in flat_idx]


def over_under_probs(mat: np.ndarray, lines: list[float]) -> dict[float, float]:
    n = mat.shape[0]
    totals = np.add.outer(np.arange(n), np.arange(n))
    return {line: float(mat[totals > line].sum()) for line in lines}


def btts_prob(mat: np.ndarray) -> float:
    return float(mat[1:, 1:].sum())


def predict_match(cfg: Config, home: str, away: str, model: DixonColesModel,
                  knockout: bool = True, importance: str | None = None) -> dict:
    from src.importance import factors_for_level, level_for_round

    ctx = find_bracket_context(cfg, home, away)
    injuries_atk_h, injuries_atk_a, injuries_def_h, injuries_def_a = apply_injuries_to_model(
        model, home, away, ctx["match_id"], cfg
    )

    # importancia: override explícito si se pasa; si no, se deriva de la ronda.
    level = importance or level_for_round(cfg, ctx.get("round"))
    imp_mult, imp_comp = factors_for_level(cfg, level)

    mat = model.score_matrix(home, away, ctx["neutral"], injuries_atk_h, injuries_atk_a,
                              injuries_def_h, injuries_def_a, imp_mult, imp_comp)
    p_home, p_draw, p_away = (float(np.tril(mat, -1).sum()), float(np.trace(mat)), float(np.triu(mat, 1).sum()))

    result = {
        "home": home, "away": away, "context": ctx,
        "importance": level, "imp_goal_mult": imp_mult, "imp_compress": imp_comp,
        "p_home_win": p_home, "p_draw": p_draw, "p_away_win": p_away,
        "over_under": over_under_probs(mat, cfg.output.score_over_under_lines),
        "btts_yes": btts_prob(mat),
        "top_scorelines": top_scorelines(mat, n=5),
        "expected_goals_home": float(sum(i * mat[i, :].sum() for i in range(mat.shape[0]))),
        "expected_goals_away": float(sum(j * mat[:, j].sum() for j in range(mat.shape[1]))),
        "score_matrix": mat,
    }

    if knockout:
        adv = advance_probabilities(model, home, away, cfg, ctx["neutral"],
                                     injuries_atk_h, injuries_atk_a, injuries_def_h, injuries_def_a,
                                     imp_mult, imp_comp)
        result["advance"] = adv

    return result


def print_prediction(pred: dict) -> None:
    home, away = pred["home"], pred["away"]
    ctx = pred["context"]
    print(f"\n=== {TEAM_NAMES.get(home, home)} vs {TEAM_NAMES.get(away, away)} ===")
    if ctx["round"]:
        print(f"Ronda: {ctx['round']}   Sede: {ctx['venue']}   Neutral: {ctx['neutral']}")
    if pred.get("importance", "normal") != "normal":
        print(f"Importancia: {pred['importance']} (x{pred['imp_goal_mult']:.2f} goles, "
              f"compresión favoritismo {pred['imp_compress']:.0%})")
    print(f"\n1X2:  Local {pred['p_home_win']:.1%}   Empate {pred['p_draw']:.1%}   Visitante {pred['p_away_win']:.1%}")
    print(f"Goles esperados: {home} {pred['expected_goals_home']:.2f} - {pred['expected_goals_away']:.2f} {away}")

    print("\nOver/Under:")
    for line, p in pred["over_under"].items():
        print(f"  Over {line}: {p:.1%}   Under {line}: {1-p:.1%}")
    print(f"\nAmbos marcan (BTTS): {pred['btts_yes']:.1%}")

    print("\nMarcadores más probables:")
    for hg, ag, p in pred["top_scorelines"]:
        print(f"  {hg}-{ag}: {p:.1%}")

    if "advance" in pred:
        adv = pred["advance"]
        print(f"\nProbabilidad de avanzar ({home}): {adv['p_home_advances']:.1%}"
              f"  (90': {adv['p_home_win_90']:.1%}, prórroga: {adv['p_home_win_et']:.1%},"
              f" penales: {adv['p_home_wins_penalties']:.1%})")
        print(f"Probabilidad de avanzar ({away}): {adv['p_away_advances']:.1%}"
              f"  (90': {adv['p_away_win_90']:.1%}, prórroga: {adv['p_away_win_et']:.1%},"
              f" penales: {adv['p_away_wins_penalties']:.1%})")
        print(f"Probabilidad de llegar a penales: {adv['p_reaches_penalties']:.1%}")


def export_prediction_csv(pred: dict, cfg: Config) -> None:
    out_dir = resolve_path(cfg.output.export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {"metric": "p_home_win", "value": pred["p_home_win"]},
        {"metric": "p_draw", "value": pred["p_draw"]},
        {"metric": "p_away_win", "value": pred["p_away_win"]},
        {"metric": "btts_yes", "value": pred["btts_yes"]},
        {"metric": "expected_goals_home", "value": pred["expected_goals_home"]},
        {"metric": "expected_goals_away", "value": pred["expected_goals_away"]},
    ]
    for line, p in pred["over_under"].items():
        rows.append({"metric": f"over_{line}", "value": p})
    for hg, ag, p in pred["top_scorelines"]:
        rows.append({"metric": f"score_{hg}-{ag}", "value": p})
    if "advance" in pred:
        for k, v in pred["advance"].items():
            if k != "score_matrix_90":
                rows.append({"metric": k, "value": v})

    path = out_dir / f"predict_{pred['home']}_{pred['away']}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"\nExportado: {path}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Predice un partido puntual del Mundial 2026.")
    parser.add_argument("--match", required=True, help="Ej. 'Francia-Paraguay'")
    parser.add_argument("--no-knockout", action="store_true",
                         help="Tratar como partido de fase de grupos (sin prórroga/penales).")
    args = parser.parse_args()

    cfg = load_config()
    home, away = parse_match_arg(args.match)

    print("Seleccionando el mejor modelo por evaluación (ver src.evaluate)...")
    report = select_and_evaluate(cfg)
    print(f"Modelo: dixon_coles_decay (xi={report['xi']:.5f}, rho={report['rho']:.3f}); "
          f"RPS backtest: ver 'python -m src.evaluate' para la tabla completa.")

    pred = predict_match(cfg, home, away, report["model"], knockout=not args.no_knockout)
    print_prediction(pred)
    if cfg.output.get("csv_export", True):
        export_prediction_csv(pred, cfg)


if __name__ == "__main__":
    main()
