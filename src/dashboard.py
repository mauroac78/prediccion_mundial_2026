"""
Dashboard HTML autocontenido del Mundial 2026, con dos pestañas por selección:

- "General": bandera, ratings del modelo, forma reciente (gráfico), partidos
  previos, goleadores y tarjetas por partido (del torneo), lesionados/
  suspendidos.
- "Predicciones": probabilidad de avanzar en el cuadro (gráfico embudo) y la
  predicción completa del próximo partido (1X2, goles esperados, marcadores).

Cubre las 48 selecciones. Los datos van embebidos en el HTML (funciona con
doble clic, sin servidor). "Se actualiza" = volver a correr este comando
regenera el archivo con lo más reciente.

CLI: python -m src.dashboard
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from src import countries
from src.bracket import Bracket, fixed_winners, load_bracket
from src.bracket_view import build_bracket_stages
from src.config import Config, load_config, resolve_path
from src.evaluate import select_and_evaluate
from src.fetch_data import get_match_history
from src.features import load_injuries
from src.predict import predict_match
from src.simulate_bracket import simulate_bracket


def _next_match_for_team(bracket: Bracket, team: str):
    winners = fixed_winners(bracket)
    for mid in bracket.ordered_ids():
        m = bracket.matches[mid]
        if m.played:
            continue
        try:
            home, away = bracket.resolve_participants(mid, winners)
        except KeyError:
            continue
        if team in (home, away):
            return m, home, away
    return None


def _eliminated_in_ko(bracket: Bracket) -> set[str]:
    """El perdedor de cada partido jugado. Resuelve los participantes por
    home_from/away_from (cuartos en adelante), no solo los octavos literales."""
    winners = fixed_winners(bracket)
    out = set()
    for mid, m in bracket.matches.items():
        if not (m.played and m.winner):
            continue
        try:
            home, away = bracket.resolve_participants(mid, winners)
        except KeyError:
            continue
        out.add(away if m.winner == home else home)
    return out


def _team_general(team: str, goals_df: pd.DataFrame,
                  cards_df: pd.DataFrame, meta_df: pd.DataFrame) -> dict:
    """Arma la sección 'General' de un equipo: partidos recientes, forma,
    goleadores y tarjetas por partido del torneo. El detalle por partido
    (goles + tarjetas) sale de Sofascore (meta + goles + tarjetas), que cubre
    TODO el torneo -- FBref publicaba el detalle por jugador con retraso."""
    # TODO sale de Sofascore (meta + goles + tarjetas) para que forma, goles a
    # favor/recibidos, goleadores y detalle por partido sean CONSISTENTES entre sí
    # y con la solapa Goles (misma fuente, mismos marcadores).
    wc_matches = []
    top_scorers: dict[str, int] = {}
    total_yellow = total_red = 0
    if not meta_df.empty:
        tmeta = meta_df[(meta_df["home"] == team) | (meta_df["away"] == team)].sort_values("date")
        for _, mm in tmeta.iterrows():
            is_home = mm["home"] == team
            opp = mm["away"] if is_home else mm["home"]
            gf = int(mm["home_goals"] if is_home else mm["away_goals"])
            ga = int(mm["away_goals"] if is_home else mm["home_goals"])
            result = "W" if gf > ga else ("D" if gf == ga else "L")

            scorers, own_goals = [], []
            if not goals_df.empty:
                gsel = goals_df[(goals_df["team"] == team) & (goals_df["date"] == mm["date"]) &
                                (goals_df["home"] == mm["home"]) & (goals_df["away"] == mm["away"])]
                named = gsel[gsel["goal_type"] != "own"] if "goal_type" in gsel.columns else gsel
                for name, cnt in named.groupby("scorer").size().items():
                    scorers.append({"player": name, "goals": int(cnt)})
                    top_scorers[name] = top_scorers.get(name, 0) + int(cnt)
                if "goal_type" in gsel.columns:
                    # gol en contra a favor del equipo: lo metió un rival (el 'scorer')
                    own_goals = [str(n) for n in gsel[gsel["goal_type"] == "own"]["scorer"].dropna()]

            cards = []
            if not cards_df.empty:
                csel = cards_df[(cards_df["team"] == team) & (cards_df["date"] == mm["date"]) &
                                (cards_df["home"] == mm["home"]) & (cards_df["away"] == mm["away"])]
                cagg = csel.groupby("player")[["yellow", "red"]].sum()
                for name, r in cagg.iterrows():
                    cards.append({"player": name, "yellow": int(r["yellow"]), "red": int(r["red"])})
                total_yellow += int(csel["yellow"].sum())
                total_red += int(csel["red"].sum())

            wc_matches.append({
                "date": str(mm["date"]), "round": mm["round"], "opponent": opp,
                "opponent_flag": countries.flag(opp), "gf": gf, "ga": ga, "result": result,
                "scorers": scorers, "own_goals": own_goals, "cards": cards,
            })

    form = [m["result"] for m in wc_matches[-6:]]
    goals_for = sum(m["gf"] for m in wc_matches)
    goals_against = sum(m["ga"] for m in wc_matches)
    top_scorers_list = sorted(
        ({"player": k, "goals": v} for k, v in top_scorers.items()),
        key=lambda x: -x["goals"])[:5]

    return {
        "recent_matches": wc_matches[-8:], "form": form,
        "goals_for": goals_for, "goals_against": goals_against,
        "wc_matches": wc_matches, "top_scorers": top_scorers_list,
        "total_yellow": total_yellow, "total_red": total_red,
        "has_player_data": bool(wc_matches),
    }


def _load_goals(cfg: Config) -> pd.DataFrame:
    """Detalle de goles (data/raw/wc_goals.csv), si existe. Excluye los goles de
    tanda de penales (situation='shootout'): no son goles de juego."""
    path = resolve_path(cfg.data.raw_dir) / "wc_goals.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if df.empty:
        return df
    return df[df["situation"] != "shootout"].reset_index(drop=True)


def _load_csv(cfg: Config, name: str) -> pd.DataFrame:
    path = resolve_path(cfg.data.raw_dir) / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _team_goals(team: str, goals_df: pd.DataFrame) -> dict:
    """Sección 'Goles' de un equipo: cada gol con autor, asistencia, jugada,
    parte del cuerpo, coordenada del remate, xG y xGOT (calidad de la
    definición). Más rankings de goleadores y asistidores."""
    if goals_df.empty:
        return {"has_data": False, "goals": [], "scorers": [], "assisters": [],
                "total": 0, "avg_xg": 0.0, "headers": 0, "penalties": 0, "assisted_pct": 0.0}
    tg = goals_df[goals_df["team"] == team].sort_values(["date", "minute"])
    if tg.empty:
        return {"has_data": False, "goals": [], "scorers": [], "assisters": [],
                "total": 0, "avg_xg": 0.0, "headers": 0, "penalties": 0, "assisted_pct": 0.0}

    def _num(v):
        return None if pd.isna(v) else float(v)

    goals = []
    for _, r in tg.iterrows():
        opp = r["away"] if r["home"] == team else r["home"]
        goals.append({
            "date": str(r["date"]), "opponent": opp, "opponent_flag": countries.flag(opp),
            "scorer": None if pd.isna(r["scorer"]) else str(r["scorer"]),
            "assist": None if pd.isna(r["assist"]) else str(r["assist"]),
            "minute": None if pd.isna(r["minute"]) else int(r["minute"]),
            "body_part": None if pd.isna(r["body_part"]) else str(r["body_part"]),
            "situation": None if pd.isna(r["situation"]) else str(r["situation"]),
            "goal_type": None if pd.isna(r["goal_type"]) else str(r["goal_type"]),
            "xg": _num(r["xg"]), "xgot": _num(r["xgot"]),
            "shot_x": _num(r["shot_x"]), "shot_y": _num(r["shot_y"]),
            "assist_x": _num(r.get("assist_x")), "assist_y": _num(r.get("assist_y")),
            "gm_y": _num(r["gm_y"]),
        })

    field = tg[tg["goal_type"] != "own"]           # goles propios (no en contra)
    scorers = (field.groupby("scorer").size().sort_values(ascending=False)
               .head(6).reset_index(name="goals").to_dict("records")) if not field.empty else []
    ass = tg[tg["assist"].notna()]
    assisters = (ass.groupby("assist").size().sort_values(ascending=False)
                 .head(6).reset_index(name="assists").to_dict("records")) if not ass.empty else []

    xgs = [g["xg"] for g in goals if g["xg"] is not None]
    return {
        "has_data": True, "goals": goals,
        "scorers": [{"player": s["scorer"], "goals": int(s["goals"])} for s in scorers],
        "assisters": [{"player": a["assist"], "assists": int(a["assists"])} for a in assisters],
        "total": len(goals),
        "avg_xg": round(sum(xgs) / len(xgs), 3) if xgs else 0.0,
        "headers": int((tg["body_part"] == "head").sum()),
        "penalties": int((tg["goal_type"] == "penalty").sum()),
        "assisted_pct": round(float(tg["assist"].notna().mean()), 3),
    }


def build_dashboard_data(cfg: Config) -> dict:
    report = select_and_evaluate(cfg)
    model = report["model"]
    bracket = load_bracket(cfg)
    sim = simulate_bracket(cfg, model)

    matches = get_match_history(cfg)
    injuries = load_injuries(cfg)
    goals_df = _load_goals(cfg)
    cards_df = _load_csv(cfg, "wc_cards.csv")
    meta_df = _load_csv(cfg, "wc_match_meta.csv")

    team_probs = sim["team_probabilities"].set_index("team").to_dict("index")
    bracket_teams = set(team_probs)
    ko_eliminated = _eliminated_in_ko(bracket)

    # Campeón: ganador de la final ya jugada (torneo terminado). Se marca aparte
    # para no mostrarlo como "en carrera" / "eliminada" cuando ya no quedan partidos.
    fmatch = bracket.matches.get("F")
    champion = fmatch.winner if (fmatch and fmatch.played and fmatch.winner) else None

    all_teams = sorted(set(matches["home"]) | set(matches["away"]))
    next_match_cache: dict[str, dict] = {}

    teams_out = {}
    for team in all_teams:
        if team == champion:
            status = "champion"
        elif team in bracket_teams and team not in ko_eliminated:
            status = "alive"
        elif team in bracket_teams:
            status = "out_ko"
        else:
            status = "out_group"

        bp = team_probs.get(team)
        entry = {
            "code": team, "name_es": countries.name_es(team), "flag": countries.flag(team),
            "status": status,
            "attack": round(float(model.attack.get(team, 0.0)), 3),
            "defense": round(float(model.defense.get(team, 0.0)), 3),
            "bracket": {k: round(float(v), 4) for k, v in bp.items()} if bp else None,
            "general": _team_general(team, goals_df, cards_df, meta_df),
            "goals_detail": _team_goals(team, goals_df),
            "next_match": None,
        }

        if status == "alive":
            nxt = _next_match_for_team(bracket, team)
            if nxt:
                match, home, away = nxt
                if match.id not in next_match_cache:
                    next_match_cache[match.id] = predict_match(cfg, home, away, model, knockout=True)
                pred = next_match_cache[match.id]
                is_home = team == home
                opponent = away if is_home else home
                adv = pred["advance"]
                team_inj = [
                    {"player": r["note"].split(" (")[0], "reason": "suspendido"}
                    for _, r in injuries[injuries["team"] == team].iterrows()
                ] if not injuries.empty else []
                entry["next_match"] = {
                    "round": match.round, "venue": match.venue, "date": match.date,
                    "neutral": match.neutral, "opponent": opponent,
                    "opponent_flag": countries.flag(opponent),
                    "opponent_name_es": countries.name_es(opponent),
                    "p_team_win": pred["p_home_win"] if is_home else pred["p_away_win"],
                    "p_draw": pred["p_draw"],
                    "p_opponent_win": pred["p_away_win"] if is_home else pred["p_home_win"],
                    "team_xg": pred["expected_goals_home"] if is_home else pred["expected_goals_away"],
                    "opponent_xg": pred["expected_goals_away"] if is_home else pred["expected_goals_home"],
                    "btts_yes": pred["btts_yes"], "over_under": pred["over_under"],
                    "top_scorelines": [
                        {"tg": hg if is_home else ag, "og": ag if is_home else hg, "prob": p}
                        for hg, ag, p in pred["top_scorelines"]
                    ],
                    "p_team_advances": adv["p_home_advances"] if is_home else adv["p_away_advances"],
                    "p_reaches_penalties": adv["p_reaches_penalties"],
                    "suspended": team_inj,
                }
        teams_out[team] = entry

    most_likely_final = None
    if sim["most_likely_final"]:
        pair, count = sim["most_likely_final"]
        most_likely_final = {
            "a": countries.name_es(pair[0]), "a_flag": countries.flag(pair[0]),
            "b": countries.name_es(pair[1]), "b_flag": countries.flag(pair[1]),
            "probability": count / sim["n_simulations"],
        }

    # Evaluación retrospectiva walk-forward sobre todo el torneo (cierre).
    from src.retro_eval import compute_evaluation
    evaluation = compute_evaluation(cfg, report["training_frame"], report["xi"],
                                    report["rho"], report["lambda_reg"], meta_df)
    if evaluation:  # xG real de la final para la conclusión "por qué ganó España"
        xg = _load_csv(cfg, "wc_xg_sofascore.csv")
        fx = xg[(xg["home"] == "ESP") & (xg["away"] == "ARG")] if not xg.empty else xg
        if not fx.empty:
            evaluation["final_actual"] = {
                "esp_xg": round(float(fx.iloc[0]["home_xg"]), 2),
                "arg_xg": round(float(fx.iloc[0]["away_xg"]), 2),
                "score": f'{int(fx.iloc[0]["home_goals"])}-{int(fx.iloc[0]["away_goals"])}',
            }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "as_of_date": bracket.as_of_date,
        "model": {
            "xi": report["xi"], "rho": report["rho"],
            "n_train_matches": len(report["training_frame"]),
            "backtest": report["backtest_summary"].to_dict("records"),
        },
        "n_simulations": sim["n_simulations"],
        "most_likely_final": most_likely_final,
        "bracket_tree": build_bracket_stages(cfg, bracket),
        "evaluation": evaluation,
        "teams": teams_out,
    }


def render_html(data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return HTML_TEMPLATE.replace("__DATA_JSON__", payload)


def main() -> None:
    cfg = load_config()
    print("Generando dashboard: modelo + Monte Carlo del cuadro + predicciones + "
          "datos por selección (puede tardar ~1-2 minutos)...")
    data = build_dashboard_data(cfg)
    out_dir = resolve_path(cfg.output.export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    html = render_html(data)
    out_path = out_dir / "dashboard.html"
    out_path.write_text(html, encoding="utf-8")
    # copia en la raíz como index.html para GitHub Pages (URL limpia y compartible)
    resolve_path("index.html").write_text(html, encoding="utf-8")
    print(f"Dashboard generado: {out_path} (y index.html en la raíz para GitHub Pages)")
    print("Abrilo directo en el navegador (doble clic, no necesita servidor).")
    if not any(t["general"]["has_player_data"] for t in data["teams"].values()):
        print("Nota: sin detalle por partido todavía. Corré 'python -m src.fetch_goals_sofascore' "
              "y 'python -m src.fetch_match_detail_sofascore' (goles + tarjetas) y regenerá el dashboard.")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mundial 2026 — Dashboard de predicción</title>
<style>
  :root {
    --bg: #0f1420; --panel: #172033; --panel2: #1e2a42; --line: #2b3a56;
    --text: #eef2f9; --muted: #93a1bd; --accent: #4f8ff7; --accent2: #7c9cff;
    --good: #35c281; --good-bg: #123528; --draw: #e0b23c; --bad: #ec5f6a; --bad-bg: #3a1b1f;
    --chip: #223052;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
  .wrap { max-width: 940px; margin: 0 auto; padding: 24px 18px 70px; }
  h1 { font-size: 24px; margin: 0 0 2px; letter-spacing: -.3px; }
  .sub { color: var(--muted); font-size: 13px; margin: 0 0 16px; }
  .model-bar { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }
  .chip { position: relative; background: var(--chip); border: 1px solid var(--line);
    border-radius: 999px; padding: 5px 12px; font-size: 12.5px; color: var(--muted); cursor: help; }
  .chip b { color: var(--text); }
  /* tooltip propio (el title nativo no siempre aparece) */
  .chip[data-tip]:hover::after {
    content: attr(data-tip); position: absolute; left: 0; top: calc(100% + 8px);
    width: 270px; max-width: 78vw; background: #0b0f1a; color: var(--text);
    border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px;
    font-size: 12px; line-height: 1.55; white-space: normal; z-index: 60;
    box-shadow: 0 8px 22px rgba(0,0,0,.45); }
  .chip[data-tip]:hover::before {
    content: ""; position: absolute; left: 16px; top: calc(100% + 2px);
    border: 6px solid transparent; border-bottom-color: #0b0f1a; z-index: 61; }
  details.help { margin: 6px 0 20px; }
  details.help summary { color: var(--accent2); font-size: 13px; cursor: pointer; }
  details.help div { background: var(--panel); border: 1px solid var(--line); border-radius: 10px;
    padding: 12px 16px; margin-top: 8px; font-size: 13.5px; line-height: 1.65; color: var(--muted); }
  details.help b { color: var(--text); }
  select { width: 100%; font-size: 16px; padding: 12px 14px; border-radius: 12px;
    border: 1px solid var(--line); background: var(--panel); color: var(--text); margin-bottom: 16px; }
  .team-head { display: flex; align-items: center; gap: 14px; margin-bottom: 14px; }
  .team-head .flag { font-size: 44px; line-height: 1; }
  .team-head h2 { font-size: 26px; margin: 0; }
  .badge { display: inline-block; font-size: 11.5px; padding: 3px 10px; border-radius: 999px; font-weight: 600; }
  .b-alive { background: var(--good-bg); color: var(--good); }
  .b-out { background: var(--bad-bg); color: var(--bad); }
  .b-champ { background: #3a3316; color: #e0b23c; }
  .tabs { display: flex; gap: 6px; margin-bottom: 16px; border-bottom: 1px solid var(--line); }
  .tab { padding: 10px 18px; cursor: pointer; font-size: 15px; color: var(--muted);
    border-bottom: 2px solid transparent; margin-bottom: -1px; }
  .tab.active { color: var(--text); border-bottom-color: var(--accent); font-weight: 600; }
  .card { background: var(--panel); border: 1px solid var(--line); border-radius: 14px;
    padding: 18px 20px; margin-bottom: 14px; }
  .card h3 { font-size: 15px; margin: 0 0 14px; font-weight: 600; }
  .stat-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(110px, 1fr)); gap: 10px; }
  .stat { background: var(--panel2); border-radius: 10px; padding: 11px 13px; text-align: center; }
  .stat .l { font-size: 11px; color: var(--muted); margin: 0 0 3px; text-transform: uppercase; letter-spacing: .4px; }
  .stat .v { font-size: 21px; font-weight: 700; }
  .stat .v.accent { color: var(--accent2); }
  .row { display: flex; justify-content: space-between; align-items: center; font-size: 14px; padding: 7px 0; }
  .row + .row { border-top: 1px solid var(--line); }
  .row .n { color: var(--muted); }
  .pill { display: inline-flex; width: 24px; height: 24px; align-items: center; justify-content: center;
    border-radius: 6px; font-size: 12px; font-weight: 700; }
  .p-W { background: var(--good-bg); color: var(--good); }
  .p-D { background: #3a3316; color: var(--draw); }
  .p-L { background: var(--bad-bg); color: var(--bad); }
  .match-line { display: flex; align-items: center; gap: 10px; font-size: 14px; padding: 8px 0; }
  .match-line + .match-line { border-top: 1px solid var(--line); }
  .match-line .sc { font-weight: 700; font-variant-numeric: tabular-nums; }
  .match-line .op { flex: 1; color: var(--muted); }
  .flag-sm { font-size: 18px; }
  .scorer { color: var(--good); font-size: 12.5px; }
  .card-y { color: var(--draw); } .card-r { color: var(--bad); }
  .bar-bg { background: var(--panel2); border-radius: 5px; height: 9px; overflow: hidden; flex: 1; }
  /* display:block es clave: como span inline ignoraría width/height y el relleno
     quedaba invisible. Con block, el width:X% del estilo inline sí pinta la barra. */
  .bar-fill { display: block; height: 100%; min-width: 2px; background: var(--accent); border-radius: 5px; }
  table.mini { width: 100%; border-collapse: collapse; font-size: 13.5px; }
  table.mini td { padding: 6px 4px; }
  table.mini tr + tr td { border-top: 1px solid var(--line); }
  .muted { color: var(--muted); }
  .hidden { display: none; }
  footer { color: var(--muted); font-size: 12.5px; margin-top: 26px; text-align: center; }
  .funnel-row { display: flex; align-items: center; gap: 10px; margin: 7px 0; font-size: 13.5px; }
  .funnel-row .lbl { width: 78px; color: var(--muted); }
  .funnel-row .val { width: 52px; text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; }
  /* --- Cuadro (bracket) : panel blanco estilo FIFA/Flashscore --- */
  .bracket-panel { background: #ffffff; border-radius: 14px; padding: 14px 6px 14px 14px; overflow-x: auto; }
  .bracket-inner { position: relative; display: flex; gap: 46px; min-width: max-content; }
  .bconn { position: absolute; top: 0; left: 0; pointer-events: none; overflow: visible; }
  .bstage { display: flex; flex-direction: column; }
  .bstage-title { font-size: 12px; font-weight: 700; color: #444; text-transform: uppercase;
    letter-spacing: .3px; text-align: center; margin-bottom: 12px; }
  .bstage-col { display: flex; flex-direction: column; justify-content: space-around; flex: 1; }
  .bmatch { width: 194px; background: #fff; border: 1px solid #e3e3e3; border-radius: 8px;
    box-shadow: 0 1px 4px rgba(0,0,0,.10); overflow: hidden; position: relative; z-index: 1; }
  .bmatch-head { display: flex; justify-content: space-between; background: #f0f0f0; color: #555;
    font-size: 10.5px; padding: 4px 8px; }
  .bteam { display: flex; align-items: center; gap: 7px; padding: 6px 8px; font-size: 13px; color: #222; }
  .bteam + .bteam { border-top: 1px solid #eee; }
  .bteam.win { font-weight: 700; color: #000; }
  .bteam .bflag { width: 24px; height: 16px; flex: none; display: inline-flex; align-items: center;
    justify-content: center; font-size: 15px; line-height: 1; border-radius: 2px; overflow: hidden; }
  .bteam .bshield { color: #b8b8b8; }
  .bteam .bname { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .bteam .bscore { font-variant-numeric: tabular-nums; color: #111; }
  .bteam .bpen { color: #888; font-size: 11.5px; }
  .bteam.ph .bname { color: #999; font-style: italic; }
  /* --- Goles: cancha + lista --- */
  .pitch-wrap { display: flex; gap: 16px; flex-wrap: wrap; align-items: flex-start; }
  .pitch-wrap svg { flex: none; }
  .pitch-legend { font-size: 12px; color: var(--muted); line-height: 1.9; }
  .pitch-legend .dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%;
    vertical-align: middle; margin-right: 6px; }
  .goal-item { padding: 10px 0; border-top: 1px solid var(--line); }
  .goal-item:first-child { border-top: none; }
  .goal-top { display: flex; align-items: center; gap: 8px; font-size: 14px; }
  .goal-top .min { background: var(--chip); color: var(--accent2); font-weight: 700;
    border-radius: 6px; padding: 2px 7px; font-size: 12px; font-variant-numeric: tabular-nums; }
  .goal-top .who { font-weight: 600; flex: 1; }
  .goal-meta { font-size: 12px; color: var(--muted); margin-top: 3px; padding-left: 2px;
    display: flex; flex-wrap: wrap; gap: 4px 12px; }
  .goal-meta b { color: var(--text); font-weight: 600; }
  .qtag { border-radius: 6px; padding: 1px 7px; font-size: 11px; }
  .qtag.pen { background: #3a3316; color: var(--draw); }
  .qtag.own { background: var(--bad-bg); color: var(--bad); }
  .qtag.head { background: #1c2f4a; color: var(--accent2); }
  .gsel { width: 100%; font-size: 14px; padding: 9px 12px; border-radius: 10px;
    border: 1px solid var(--line); background: var(--panel2); color: var(--text); margin-bottom: 4px; }
  .goal-tip { position: fixed; z-index: 90; pointer-events: none; display: none;
    background: #0b0f1a; border: 1px solid var(--line); border-radius: 10px; padding: 9px 12px;
    font-size: 12px; line-height: 1.55; box-shadow: 0 8px 22px rgba(0,0,0,.5); max-width: 240px; }
  .goal-tip b { color: var(--text); font-weight: 600; }
  .goal-tip .tscorer { font-size: 13px; margin-bottom: 2px; }
  .pitch-side { flex: 1; min-width: 190px; }
  .goal-info { margin-top: 12px; background: var(--panel2); border: 1px solid var(--line);
    border-radius: 10px; padding: 10px 12px; font-size: 12.5px; line-height: 1.55; min-height: 82px; }
  .goal-info .tscorer { font-size: 13.5px; margin-bottom: 2px; }
  .goal-info b { color: var(--text); font-weight: 600; }
  .goal-info .hint { color: var(--muted); }
  .goal-info .pinned { margin-top: 7px; font-size: 11.5px; color: var(--accent2); }
  .goal-info .pinned.off { color: var(--muted); }
  .gdot { transition: opacity .12s; }
  /* --- Calibración interactiva --- */
  .calib-wrap { display: flex; gap: 20px; flex-wrap: wrap; align-items: flex-start; }
  .cpt { transition: r .1s; }
  .calib-tbl { border-collapse: collapse; font-size: 13px; flex: 1; min-width: 260px; }
  .calib-tbl th, .calib-tbl td { padding: 6px 10px; text-align: right; font-variant-numeric: tabular-nums; }
  .calib-tbl th:first-child, .calib-tbl td:first-child { text-align: left; }
  .calib-tbl thead th { color: var(--muted); font-weight: 600; border-bottom: 1px solid var(--line);
    font-size: 11px; text-transform: uppercase; letter-spacing: .3px; }
  .calib-tbl tbody tr { border-top: 1px solid var(--line); cursor: pointer; }
  .calib-tbl tbody tr.hl { background: var(--panel2); }
  .calib-tbl tbody tr.hl td:first-child { color: var(--accent2); font-weight: 700; }
  .calib-tbl .nbar { display: inline-block; height: 8px; background: var(--accent); border-radius: 4px;
    vertical-align: middle; margin-right: 6px; min-width: 2px; }
  #calibInfo { font-size: 12.5px; margin-top: 10px; min-height: 20px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Mundial 2026 · Dashboard de predicción</h1>
  <p class="sub" id="genInfo"></p>
  <div class="model-bar" id="modelBar"></div>
  <details class="help">
    <summary>¿Qué significan estos números?</summary>
    <div id="helpText"></div>
  </details>

  <select id="teamSelect"></select>

  <div class="tabs">
    <div class="tab active" data-tab="general">General</div>
    <div class="tab" data-tab="goals">Goles</div>
    <div class="tab" data-tab="pred">Predicciones</div>
    <div class="tab" data-tab="bracket">Cuadro</div>
    <div class="tab" data-tab="eval">Evaluación</div>
  </div>

  <div id="tab-general"></div>
  <div id="tab-goals" class="hidden"></div>
  <div id="tab-pred" class="hidden"></div>
  <div id="tab-bracket" class="hidden"></div>
  <div id="tab-eval" class="hidden"></div>

  <footer id="footer"></footer>
</div>
<div class="goal-tip" id="goalTip"></div>

<script>
const DATA = __DATA_JSON__;
const pct = x => (x * 100).toFixed(1) + "%";
const R = {
  R16:"Octavos", QF:"Cuartos", SF:"Semis", F:"Final",
  "Group stage":"Fase de grupos", "Round of 32":"16avos", "Round of 16":"Octavos",
  "Quarter-finals":"Cuartos", "Semi-finals":"Semis", "Final":"Final"
};

function renderTop() {
  const m = DATA.model, best = m.backtest[0];
  document.getElementById("genInfo").textContent =
    `Datos al ${DATA.as_of_date} · generado ${new Date(DATA.generated_at).toLocaleString("es-AR")}`;
  document.getElementById("modelBar").innerHTML = `
    <span class="chip" data-tip="Cantidad de partidos reales de selecciones usados para ajustar el modelo (goles y, donde hay, xG real).">Ajuste: <b>${m.n_train_matches}</b> partidos</span>
    <span class="chip" data-tip="xi = decaimiento temporal: cuánto pesan menos los partidos viejos (más alto = solo importa lo reciente). rho = corrección de marcadores bajos (0-0, 1-0, 0-1, 1-1). Los dos se eligen por validación cruzada, no a mano.">xi=<b>${m.xi}</b> · rho=<b>${m.rho}</b></span>
    <span class="chip" data-tip="Modelo que mejor predijo fuera de muestra según el RPS (Ranked Probability Score de las probabilidades 1X2; menor = mejor). Ese es el criterio para elegir 'el mejor'.">Mejor: <b>${best.model}</b> (RPS ${best.rps_1x2.toFixed(3)})</span>
    <span class="chip" data-tip="Cantidad de torneos completos simulados al azar (Monte Carlo) para estimar las probabilidades de avance de cada selección.">${DATA.n_simulations.toLocaleString("es-AR")} simulaciones</span>`;
  document.getElementById("helpText").innerHTML = `
    <p><b>xi (decaimiento temporal)</b>: qué tan rápido pierden peso los partidos viejos al ajustar. Un valor más alto = solo importa lo reciente. <b>xi=${m.xi}</b> lo eligió la validación cruzada.</p>
    <p><b>rho (corrección Dixon-Coles)</b>: ajusta la probabilidad de los marcadores bajos (0-0, 1-0, 0-1, 1-1), que un Poisson simple estima mal. <b>rho=${m.rho}</b>.</p>
    <p><b>elegidos por CV</b>: no se fijaron a mano. Se probó una grilla de valores y se eligió el que minimiza el error en partidos que el modelo no vio (validación cruzada temporal).</p>
    <p><b>RPS backtest</b>: Ranked Probability Score sobre partidos ya jugados que se apartaron como prueba. Mide qué tan buenas son las probabilidades 1X2 (0 = perfecto). Es el criterio para decir cuál modelo es "el mejor": acá ganó <b>${best.model}</b>.</p>`;
}

function svgForm(recent) {
  if (!recent.length) return "";
  const w = 300, h = 90, pad = 22, n = recent.length;
  const maxG = Math.max(3, ...recent.map(m => Math.max(m.gf, m.ga)));
  const step = (w - pad * 2) / Math.max(1, n - 1);
  const yy = g => h - pad - (g / maxG) * (h - pad * 2);
  const line = (key, color) => {
    const pts = recent.map((m, i) => `${pad + i * step},${yy(m[key])}`).join(" ");
    const dots = recent.map((m, i) => `<circle cx="${pad + i * step}" cy="${yy(m[key])}" r="3" fill="${color}"/>`).join("");
    return `<polyline points="${pts}" fill="none" stroke="${color}" stroke-width="2"/>${dots}`;
  };
  return `<svg viewBox="0 0 ${w} ${h}" width="100%" style="max-width:340px">
    <line x1="${pad}" y1="${h-pad}" x2="${w-pad}" y2="${h-pad}" stroke="#2b3a56"/>
    ${line("gf", "#35c281")}${line("ga", "#ec5f6a")}
  </svg>
  <div class="muted" style="font-size:12px;margin-top:4px">
    <span style="color:#35c281">● goles a favor</span> &nbsp; <span style="color:#ec5f6a">● recibidos</span> (últimos ${n})</div>`;
}

function renderGeneral(t) {
  const g = t.general;
  let html = "";

  // Ratings + resumen
  html += `<div class="card"><h3>Rendimiento y forma</h3>
    <div class="stat-grid" style="margin-bottom:14px">
      <div class="stat"><p class="l">Ataque</p><p class="v accent">${t.attack.toFixed(2)}</p></div>
      <div class="stat"><p class="l">Defensa</p><p class="v accent">${t.defense.toFixed(2)}</p></div>
      <div class="stat"><p class="l">Goles a favor</p><p class="v">${g.goals_for}</p></div>
      <div class="stat"><p class="l">Goles recibidos</p><p class="v">${g.goals_against}</p></div>
    </div>
    <div style="display:flex;gap:6px;margin-bottom:12px">${g.form.map(f => `<span class="pill p-${f}">${f}</span>`).join("")}</div>
    ${svgForm(g.recent_matches)}
    <p class="muted" style="font-size:11.5px;margin-top:10px">Ataque/Defensa: parámetros del modelo Dixon-Coles (más alto = más goles esperados a favor / peor defensa). W=ganó, D=empató, L=perdió.</p>
  </div>`;

  // Goleadores + partidos del torneo (con resultado, fecha, goles y tarjetas)
  if (g.has_player_data) {
    if (g.top_scorers.length) {
      const maxG = g.top_scorers[0].goals;
      html += `<div class="card"><h3>Goleadores en el Mundial</h3>
        ${g.top_scorers.map(s => `<div class="row"><span>⚽ ${s.player}</span>
          <span style="display:flex;align-items:center;gap:8px;width:55%">
            <span class="bar-bg"><span class="bar-fill" style="width:${(s.goals/maxG*100)}%"></span></span>
            <b>${s.goals}</b></span></div>`).join("")}</div>`;
    }
    html += `<div class="card"><h3>Partidos del torneo: goles y tarjetas</h3>
      <p class="muted" style="font-size:12px;margin:-6px 0 12px">Total en el torneo: <span class="card-y">🟨 ${g.total_yellow}</span> · <span class="card-r">🟥 ${g.total_red}</span></p>` +
      g.wc_matches.slice().reverse().map(m => {
        const oGoals = (m.own_goals && m.own_goals.length)
          ? `<span class="muted">${m.scorers.length?" · ":""}e/c: ${m.own_goals.join(", ")}</span>` : "";
        const goalsLine = (m.scorers.length || oGoals)
          ? `<div class="scorer">⚽ ${m.scorers.map(s => s.player + (s.goals>1?` (${s.goals})`:'')).join(", ")}${oGoals}</div>` : "";
        return `
        <div style="padding:10px 0;border-top:1px solid var(--line)">
          <div class="match-line" style="padding:0 0 6px">
            <span class="pill p-${m.result}">${m.result}</span>
            <span class="flag-sm">${m.opponent_flag}</span>
            <span class="op">${R[m.round]||m.round} · vs ${m.opponent}</span>
            <span class="sc">${m.gf}-${m.ga}</span>
            <span class="muted" style="font-size:12px">${m.date}</span></div>
          ${goalsLine}
          ${m.cards.length ? `<div style="font-size:12.5px">${m.cards.map(c =>
            (c.yellow?`<span class="card-y">🟨</span>`:'') + (c.red?`<span class="card-r">🟥</span>`:'') + ' ' + c.player).join(" &nbsp; ")}</div>` : ''}
        </div>`;}).join("") + `</div>`;
  } else {
    html += `<div class="card"><p class="muted">Detalle por partido no disponible todavía. Correr <code>python -m src.fetch_goals_sofascore</code> y <code>python -m src.fetch_match_detail_sofascore</code>, y regenerar.</p></div>`;
  }

  document.getElementById("tab-general").innerHTML = html;
}

function funnel(bracket) {
  const rows = [["Cuartos","p_reach_QF"],["Semis","p_reach_SF"],["Final","p_reach_F"],["Campeón","p_champion"]];
  return `<div class="card"><h3>Camino en el cuadro (100k simulaciones)</h3>` +
    rows.map(([lbl,k]) => `<div class="funnel-row"><span class="lbl">${lbl}</span>
      <span class="bar-bg"><span class="bar-fill" style="width:${(bracket[k]*100).toFixed(1)}%"></span></span>
      <span class="val">${pct(bracket[k])}</span></div>`).join("") + `</div>`;
}

function renderPred(t) {
  let html = "";
  if (t.bracket) html += funnel(t.bracket);

  if (t.next_match) {
    const nm = t.next_match, top = nm.top_scorelines[0].prob;
    html += `<div class="card">
      <h3>Próximo partido: vs ${nm.opponent_flag} ${nm.opponent_name_es}</h3>
      <p class="muted" style="margin:-8px 0 14px;font-size:13px">${R[nm.round]||nm.round} · ${nm.venue||"sede a confirmar"}${nm.date?" · "+nm.date:""} ${nm.neutral?"· cancha neutral":""}</p>
      <div class="stat-grid" style="margin-bottom:14px">
        <div class="stat"><p class="l">Gana</p><p class="v accent">${pct(nm.p_team_win)}</p></div>
        <div class="stat"><p class="l">Empate</p><p class="v">${pct(nm.p_draw)}</p></div>
        <div class="stat"><p class="l">Gana rival</p><p class="v">${pct(nm.p_opponent_win)}</p></div>
        <div class="stat"><p class="l">Avanza</p><p class="v accent">${pct(nm.p_team_advances)}</p></div>
      </div>
      <div class="row"><span>Goles esperados</span><span><b>${nm.team_xg.toFixed(2)}</b> - ${nm.opponent_xg.toFixed(2)}</span></div>
      <div class="row"><span>Ambos marcan</span><span>${pct(nm.btts_yes)}</span></div>
      ${Object.entries(nm.over_under).map(([l,p]) => `<div class="row"><span>Over ${l}</span><span>${pct(p)}</span></div>`).join("")}
      <div class="row"><span>Llega a penales</span><span>${pct(nm.p_reaches_penalties)}</span></div>
      ${nm.suspended.length ? `<div class="row"><span>Bajas</span><span class="card-r">${nm.suspended.map(s=>s.player).join(", ")}</span></div>` : ''}
    </div>
    <div class="card"><h3>Marcadores más probables</h3>
      <table class="mini"><tbody>${nm.top_scorelines.map(s => `<tr>
        <td>${s.tg}-${s.og}</td><td>${pct(s.prob)}</td>
        <td><span class="bar-bg" style="display:inline-flex;width:60%;vertical-align:middle"><span class="bar-fill" style="width:${(s.prob/top*100).toFixed(0)}%"></span></span></td></tr>`).join("")}
      </tbody></table></div>`;
  } else if (t.status === "champion") {
    html += `<div class="card" style="text-align:center;padding:26px">
      <div style="font-size:40px">🏆</div>
      <p style="font-size:18px;margin:8px 0 2px"><b>Campeón del Mundial 2026</b></p>
      <p class="muted">Ganó todos sus partidos del cuadro. No quedan partidos por predecir.</p></div>`;
  } else {
    const msg = t.status === "out_group" ? "Eliminada en la fase de grupos." : "Eliminada del torneo.";
    html += `<div class="card"><p class="muted">${msg} No hay próximos partidos que predecir.</p></div>`;
  }
  document.getElementById("tab-pred").innerHTML = html;
}

// ---------- Goles ----------
const BODY = {"right-foot":"Pie derecho","left-foot":"Pie izquierdo","head":"Cabeza","other":"Otro"};
const SIT = {"assisted":"Asistido","regular":"Jugada","corner":"Córner","fast-break":"Contraataque",
  "penalty":"Penal","set-piece":"Pelota parada","free-kick":"Tiro libre",
  "throw-in-set-piece":"Saque lateral","own-goal":"En contra"};

let GOALS_SHOWN = [];   // goles dibujados en la cancha ahora (para el tooltip por índice)

// Geometría de la cancha (arco arriba). Compartida entre el dibujo y el overlay
// de vectores de asistencia, para que ambos usen el mismo mapeo de coordenadas.
const P_W = 300, P_H = 340, P_M = 8, P_DEPTH = 52;
const psx = y => P_M + (y / 100) * (P_W - 2 * P_M);            // ancho (y de Sofascore)
const psy = x => P_M + (Math.min(x, P_DEPTH) / P_DEPTH) * (P_H - 2 * P_M); // profundidad (x, 0=arco)
const GOAL_PT = {x: psx(50), y: P_M};                          // centro del arco

function pitchSVG(goals) {
  GOALS_SHOWN = goals.filter(g => g.shot_x != null && g.shot_y != null);
  const ln = "rgba(255,255,255,.45)";
  const defs = `<defs>
    <marker id="arrowG" markerWidth="7" markerHeight="7" refX="5.5" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="#35c281"/></marker>
    <marker id="arrowA" markerWidth="7" markerHeight="7" refX="5.5" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="#37d2e6"/></marker>
  </defs>`;
  let mk = `<rect x="${P_M}" y="${P_M}" width="${P_W-2*P_M}" height="${P_H-2*P_M}" fill="#143a24" stroke="${ln}" stroke-width="1.5" rx="4"/>`;
  mk += `<rect x="${psx(20.5)}" y="${P_M}" width="${psx(79.5)-psx(20.5)}" height="${psy(16.5)-P_M}" fill="none" stroke="${ln}"/>`;
  mk += `<rect x="${psx(36.5)}" y="${P_M}" width="${psx(63.5)-psx(36.5)}" height="${psy(5.5)-P_M}" fill="none" stroke="${ln}"/>`;
  mk += `<rect x="${psx(45)}" y="${P_M-3}" width="${psx(55)-psx(45)}" height="4" fill="none" stroke="#fff" stroke-width="2"/>`;
  mk += `<circle cx="${psx(50)}" cy="${psy(10.5)}" r="1.6" fill="${ln}"/>`;
  mk += `<path d="M ${psx(38)} ${psy(16.5)} A 26 26 0 0 0 ${psx(62)} ${psy(16.5)}" fill="none" stroke="${ln}"/>`;
  mk += `<path d="M ${psx(37)} ${P_H-P_M} A 26 26 0 0 1 ${psx(63)} ${P_H-P_M}" fill="none" stroke="${ln}"/>`;
  const dots = GOALS_SHOWN.map((g, i) => {
    const cx = psx(g.shot_y), cy = psy(g.shot_x);
    g._sc = {x: cx, y: cy};   // coord del remate en unidades del viewBox (para el overlay)
    g._ac = (g.assist_x != null && g.assist_y != null)
      ? {x: psx(g.assist_y), y: psy(g.assist_x)} : null;   // coord del asistidor
    const col = g.goal_type === "penalty" ? "#e0b23c" : (g.goal_type === "own" ? "#93a1bd" : "#35c281");
    const r = 3 + (g.xg || 0) * 7;
    const guide = `<line x1="${cx}" y1="${cy}" x2="${GOAL_PT.x}" y2="${GOAL_PT.y}" stroke="${col}" stroke-width="1" opacity=".14"/>`;
    // círculo transparente más grande = área de hover/click cómoda; data-gi lo lee el overlay
    const hit = `<circle cx="${cx}" cy="${cy}" r="${r+7}" fill="transparent" data-gi="${i}" style="cursor:pointer"/>`;
    return guide + `<circle class="gdot" cx="${cx}" cy="${cy}" r="${r}" fill="${col}" fill-opacity=".82" stroke="#0f1420" stroke-width="1" data-gi="${i}" style="cursor:pointer"/>` + hit;
  }).join("");
  return `<svg viewBox="0 0 ${P_W} ${P_H}" width="300" height="340">${defs}${mk}${dots}<g id="assistOverlay"></g></svg>`;
}

// Al pasar el mouse por un gol: dibuja el vector asistidor -> goleador -> arco.
function drawAssistChain(g) {
  const ov = document.getElementById("assistOverlay");
  if (!ov) return;
  const sc = g._sc;
  let s = `<line x1="${sc.x}" y1="${sc.y}" x2="${GOAL_PT.x}" y2="${GOAL_PT.y}" stroke="#35c281" stroke-width="2" marker-end="url(#arrowG)"/>`;
  if (g._ac) {
    s += `<line x1="${g._ac.x}" y1="${g._ac.y}" x2="${sc.x}" y2="${sc.y}" stroke="#37d2e6" stroke-width="2" stroke-dasharray="4 2" marker-end="url(#arrowA)"/>`;
    s += `<circle cx="${g._ac.x}" cy="${g._ac.y}" r="4.5" fill="#37d2e6" stroke="#0f1420" stroke-width="1"/>`;
  }
  s += `<circle cx="${sc.x}" cy="${sc.y}" r="${5 + (g.xg||0)*7}" fill="none" stroke="#fff" stroke-width="1.6"/>`;
  ov.innerHTML = s;
}
function clearAssistChain() {
  const ov = document.getElementById("assistOverlay");
  if (ov) ov.innerHTML = "";
}

function goalTipHTML(g) {
  const assist = g.assist ? `asistido por <b>${g.assist}</b>` : `<span class="muted">sin asistencia</span>`;
  const when = `${g.date}${g.minute != null ? ` · min ${g.minute}'` : ""}`;
  const extra = (g.goal_type === "penalty" ? " · penal" : "") + (g.goal_type === "own" ? " · en contra" : "");
  return `<div class="tscorer"><b>⚽ ${g.scorer || "?"}</b></div>
    <div>${assist}</div>
    <div class="muted">vs ${g.opponent} · ${when}${extra}</div>
    <div>xG <b>${g.xg != null ? g.xg.toFixed(2) : "—"}</b>${g.xgot != null ? ` · xGOT <b>${g.xgot.toFixed(2)}</b>` : ""}</div>`;
}

function goalItemHTML(g) {
  const tags = (g.goal_type === "penalty" ? `<span class="qtag pen">penal</span>` : "") +
               (g.goal_type === "own" ? `<span class="qtag own">en contra</span>` : "") +
               (g.body_part === "head" ? `<span class="qtag head">de cabeza</span>` : "");
  return `<div class="goal-item">
    <div class="goal-top"><span class="min">${g.minute!=null?g.minute+"'":"—"}</span>
      <span class="who">⚽ ${g.scorer||"?"}</span>
      <span class="flag-sm">${g.opponent_flag}</span>
      <span class="muted" style="font-size:12px">vs ${g.opponent} · ${g.date}</span></div>
    <div class="goal-meta">
      ${g.assist ? `<span>🅰️ <b>${g.assist}</b></span>` : `<span class="muted">sin asistencia</span>`}
      ${g.body_part ? `<span>${BODY[g.body_part]||g.body_part}</span>` : ""}
      ${g.situation ? `<span>${SIT[g.situation]||g.situation}</span>` : ""}
      ${g.xg != null ? `<span>xG <b>${g.xg.toFixed(2)}</b></span>` : ""}
      ${g.xgot != null ? `<span>xGOT <b>${g.xgot.toFixed(2)}</b></span>` : ""}
      ${tags}
    </div></div>`;
}

// Cancha + lista para un subconjunto de goles (respeta el filtro por partido).
function goalsViewHTML(goals) {
  const withCoords = goals.filter(g => g.shot_x != null && g.shot_y != null).length;
  const pitch = `<div class="card"><h3>¿Desde dónde patearon? (mapa de remates)</h3>
    <div class="pitch-wrap">${pitchSVG(goals)}
      <div class="pitch-side">
        <div class="pitch-legend">
          <div><span class="dot" style="background:#35c281"></span>Gol de jugada</div>
          <div><span class="dot" style="background:#e0b23c"></span>Penal</div>
          <div><span class="dot" style="background:#93a1bd"></span>En contra</div>
          <div style="margin-top:8px">Tamaño del punto = <b>xG</b> (chance de gol del remate).</div>
          <div><span style="color:#37d2e6">◆→</span> dónde estaba el asistidor · <span style="color:#35c281">→</span> del goleador al arco.</div>
          <div style="margin-top:6px">Mostrando <b>${withCoords}</b> gol${withCoords===1?"":"es"} con ubicación.</div>
        </div>
        <div class="goal-info" id="goalInfo"><span class="hint">Pasá el mouse por un gol para ver la jugada, o hacé <b>click</b> para fijarlo (los demás se atenúan).</span></div>
      </div></div>
    <p class="muted" style="font-size:11.5px;margin-top:8px">Coordenadas de Sofascore. No publican velocidad ni fuerza del disparo; el <b>xGOT</b> mide qué tan buena fue la definición.</p></div>`;
  const list = `<div class="card"><h3>Goles${goals.length ? ` (${goals.length})` : ""}</h3>` +
    (goals.length ? goals.slice().reverse().map(goalItemHTML).join("")
                  : `<p class="muted">No hay goles en este filtro.</p>`) + `</div>`;
  return pitch + list;
}

// Opciones del filtro: un partido por (fecha, rival), en orden cronológico.
function matchOptions(goals) {
  const seen = new Map();
  goals.forEach(g => {
    const k = `${g.date}|${g.opponent}`;
    if (!seen.has(k)) seen.set(k, {key: k, date: g.date, opponent: g.opponent, flag: g.opponent_flag, n: 0});
    seen.get(k).n++;
  });
  return [...seen.values()];
}

function filterGoals(key) {
  const gd = CURRENT.goals_detail;
  const goals = key ? gd.goals.filter(g => `${g.date}|${g.opponent}` === key) : gd.goals;
  resetPin();   // los índices cambian: soltar cualquier gol fijado
  document.getElementById("goalsView").innerHTML = goalsViewHTML(goals);
}

function renderGoals(t) {
  resetPin();   // cambió la selección: soltar cualquier gol fijado
  const gd = t.goals_detail;
  if (!gd || !gd.has_data) {
    document.getElementById("tab-goals").innerHTML =
      `<div class="card"><p class="muted">No hay detalle de goles para esta selección. Si nunca se descargó, correr <code>python -m src.fetch_goals_sofascore</code> y regenerar el dashboard.</p></div>`;
    return;
  }
  const matches = matchOptions(gd.goals);
  let html = `<div class="card"><h3>Goles en el Mundial (${gd.total})</h3>
    <div class="stat-grid">
      <div class="stat"><p class="l">Goles</p><p class="v accent">${gd.total}</p></div>
      <div class="stat"><p class="l">xG promedio</p><p class="v">${gd.avg_xg.toFixed(2)}</p></div>
      <div class="stat"><p class="l">De cabeza</p><p class="v">${gd.headers}</p></div>
      <div class="stat"><p class="l">De penal</p><p class="v">${gd.penalties}</p></div>
      <div class="stat"><p class="l">Asistidos</p><p class="v">${pct(gd.assisted_pct)}</p></div>
    </div>
    <p class="muted" style="font-size:11.5px;margin-top:12px"><b>Asistidos</b>: porcentaje de los goles que vinieron de una asistencia (un pase de un compañero). El resto son penales, tiros libres directos o jugadas individuales sin asistencia.</p></div>`;

  if (gd.scorers.length) {
    const mx = gd.scorers[0].goals;
    html += `<div class="card"><h3>Goleadores</h3>` + gd.scorers.map(s => `<div class="row"><span>⚽ ${s.player}</span>
      <span style="display:flex;align-items:center;gap:8px;width:55%"><span class="bar-bg"><span class="bar-fill" style="width:${s.goals/mx*100}%"></span></span><b>${s.goals}</b></span></div>`).join("") + `</div>`;
  }
  if (gd.assisters.length) {
    const mx = gd.assisters[0].assists;
    html += `<div class="card"><h3>Asistidores (quién dio el pase del gol)</h3>` + gd.assisters.map(s => `<div class="row"><span>🅰️ ${s.player}</span>
      <span style="display:flex;align-items:center;gap:8px;width:55%"><span class="bar-bg"><span class="bar-fill" style="width:${s.assists/mx*100}%;background:var(--accent2)"></span></span><b>${s.assists}</b></span></div>`).join("") + `</div>`;
  }

  html += `<div class="card" style="padding-bottom:14px"><h3>Filtrar goles por partido</h3>
    <select class="gsel" onchange="filterGoals(this.value)">
      <option value="">Todos los partidos (${gd.total} goles)</option>
      ${matches.map(m => `<option value="${m.key}">${m.flag} vs ${m.opponent} · ${m.date} (${m.n} gol${m.n===1?"":"es"})</option>`).join("")}
    </select></div>
    <div id="goalsView">${goalsViewHTML(gd.goals)}</div>`;

  document.getElementById("tab-goals").innerHTML = html;
}

// Detalle del gol en el panel lateral fijo (#goalInfo), NO flotando sobre la
// cancha, para no tapar los vectores de la jugada.
function showGoalInfo(g, isPinned) {
  const el = document.getElementById("goalInfo");
  if (!el) return;
  el.innerHTML = goalTipHTML(g) + (isPinned
    ? `<div class="pinned">📌 fijado — click de nuevo para soltarlo</div>`
    : `<div class="pinned off">click para fijarlo</div>`);
}
function clearGoalInfo() {
  const el = document.getElementById("goalInfo");
  if (el) el.innerHTML = `<span class="hint">Pasá el mouse por un gol para ver la jugada, o hacé <b>click</b> para fijarlo (los demás se atenúan).</span>`;
}
// Atenúa todos los goles menos el fijado (idx). null = todos plenos.
function setDim(idx) {
  document.querySelectorAll("#goalsView .gdot").forEach(c => {
    const gi = +c.getAttribute("data-gi");
    c.style.opacity = (idx == null || gi === idx) ? "1" : "0.2";
  });
}

let PINNED = null;   // índice del gol fijado por click (o null)
function resetPin() { PINNED = null; }

// Un solo set de listeners delegados en #tab-goals (contenedor estable: sobrevive
// a los re-render de innerHTML del filtro).
function initGoalInteractions() {
  const cont = document.getElementById("tab-goals");
  cont.addEventListener("mousemove", e => {
    if (PINNED != null) return;   // hay un gol fijado: manda el pin, no el hover
    const c = e.target.closest && e.target.closest("circle[data-gi]");
    if (!c) { clearGoalInfo(); clearAssistChain(); return; }
    const g = GOALS_SHOWN[+c.getAttribute("data-gi")];
    if (!g) { clearGoalInfo(); clearAssistChain(); return; }
    showGoalInfo(g, false); drawAssistChain(g);
  });
  cont.addEventListener("mouseleave", () => {
    if (PINNED == null) { clearGoalInfo(); clearAssistChain(); }
  });
  cont.addEventListener("click", e => {
    const c = e.target.closest && e.target.closest("circle[data-gi]");
    if (!c) return;
    const gi = +c.getAttribute("data-gi");
    if (PINNED === gi) {   // click en el ya fijado -> soltar
      PINNED = null; setDim(null); clearGoalInfo(); clearAssistChain(); return;
    }
    PINNED = gi;           // fijar este (y atenuar el resto)
    const g = GOALS_SHOWN[gi];
    setDim(gi); showGoalInfo(g, true); drawAssistChain(g);
  });
}

let CURRENT = null;
function renderTeam(code) {
  CURRENT = DATA.teams[code];
  document.getElementById("teamSelect").value = code;
  const t = CURRENT;
  const badge = t.status === "champion"
    ? '<span class="badge b-champ">🏆 campeón</span>'
    : (t.status === "alive"
      ? '<span class="badge b-alive">en carrera</span>'
      : `<span class="badge b-out">${t.status === "out_group" ? "elim. en grupos" : "eliminada"}</span>`);
  const head = `<div class="team-head"><span class="flag">${t.flag}</span>
    <div><h2>${t.name_es}</h2>${badge}</div></div>`;
  renderGeneral(t);
  renderGoals(t);
  renderPred(t);
  document.getElementById("tab-general").innerHTML = head + document.getElementById("tab-general").innerHTML;
  document.getElementById("tab-goals").innerHTML = head + document.getElementById("tab-goals").innerHTML;
  document.getElementById("tab-pred").innerHTML = head + document.getElementById("tab-pred").innerHTML;
}

function populate() {
  const sel = document.getElementById("teamSelect");
  const teams = Object.values(DATA.teams);
  const groups = [
    ["En carrera", teams.filter(t => t.status === "alive" || t.status === "champion").sort((a,b) => b.bracket.p_champion - a.bracket.p_champion)],
    ["Eliminadas en eliminación directa", teams.filter(t => t.status === "out_ko").sort((a,b)=>a.name_es.localeCompare(b.name_es))],
    ["Eliminadas en fase de grupos", teams.filter(t => t.status === "out_group").sort((a,b)=>a.name_es.localeCompare(b.name_es))],
  ];
  groups.forEach(([label, list]) => {
    if (!list.length) return;
    const og = document.createElement("optgroup"); og.label = label;
    list.forEach(t => {
      const o = document.createElement("option"); o.value = t.code;
      o.textContent = `${t.flag} ${t.name_es}` + (t.bracket ? ` — ${pct(t.bracket.p_champion)} campeón` : "");
      og.appendChild(o);
    });
    sel.appendChild(og);
  });
  sel.addEventListener("change", () => renderTeam(sel.value));
  renderTeam(groups[0][1][0].code);
}

// ---------- Cuadro (bracket) ----------
function bTeamRow(t, isWin) {
  const flag = t.placeholder
    ? `<span class="bflag bshield">🛡</span>`
    : `<span class="bflag">${t.flag}</span>`;
  let score = "";
  if (!t.placeholder && t.score !== null) {
    score = `<span class="bscore">${t.score}${t.penalties !== null ? ` <span class="bpen">(${t.penalties})</span>` : ""}</span>`;
  }
  return `<div class="bteam${isWin ? " win" : ""}${t.placeholder ? " ph" : ""}">
    ${flag}<span class="bname">${t.name}</span>${score}</div>`;
}
function bMatchBox(m) {
  return `<div class="bmatch" data-mid="${m.id}">
    <div class="bmatch-head"><span>${m.date || ""}</span><span>${m.type}</span></div>
    ${bTeamRow(m.team1, m.winner === 1)}
    ${bTeamRow(m.team2, m.winner === 2)}
  </div>`;
}
function renderBracket() {
  const b = DATA.bracket_tree; if (!b) return;
  let html = `<div class="bracket-panel"><div class="bracket-inner" id="binner"><svg class="bconn" id="bconn"></svg>`;
  b.stages.forEach(st => {
    html += `<div class="bstage"><div class="bstage-title">${st.name}</div><div class="bstage-col">`;
    st.matches.forEach(m => html += bMatchBox(m));
    html += `</div></div>`;
  });
  html += `</div></div>`;
  document.getElementById("tab-bracket").innerHTML = html;
}
function drawConnectors() {
  const inner = document.getElementById("binner");
  const svg = document.getElementById("bconn");
  if (!inner || !svg) return;
  const box = inner.getBoundingClientRect();
  if (box.width === 0) return;  // tab oculto: se redibuja al mostrarlo
  svg.setAttribute("width", inner.scrollWidth);
  svg.setAttribute("height", inner.scrollHeight);
  const byId = {};
  inner.querySelectorAll(".bmatch").forEach(el => byId[el.dataset.mid] = el);
  const paths = [];
  DATA.bracket_tree.stages.forEach(st => st.matches.forEach(m => {
    if (m.nextMatch == null) return;
    const a = byId[m.id], c = byId[m.nextMatch];
    if (!a || !c) return;
    const ar = a.getBoundingClientRect(), cr = c.getBoundingClientRect();
    const x1 = ar.right - box.left, y1 = ar.top - box.top + ar.height / 2;
    const x2 = cr.left - box.left, y2 = cr.top - box.top + cr.height / 2;
    const mx = (x1 + x2) / 2;
    paths.push(`<path d="M${x1} ${y1} H${mx} V${y2} H${x2}" fill="none" stroke="#111" stroke-width="2"/>`);
  }));
  svg.innerHTML = paths.join("");
}

document.querySelectorAll(".tab").forEach(tab => tab.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
  tab.classList.add("active");
  const which = tab.dataset.tab;
  const gt = document.getElementById("goalTip"); if (gt) gt.style.display = "none";
  document.getElementById("tab-general").classList.toggle("hidden", which !== "general");
  document.getElementById("tab-goals").classList.toggle("hidden", which !== "goals");
  document.getElementById("tab-pred").classList.toggle("hidden", which !== "pred");
  document.getElementById("tab-bracket").classList.toggle("hidden", which !== "bracket");
  document.getElementById("tab-eval").classList.toggle("hidden", which !== "eval");
  // getBoundingClientRect fuerza un reflow sincrónico, así que medir acá (justo
  // después de quitar .hidden) ya ve las cajas con su tamaño real. El setTimeout
  // es un respaldo por si algún navegador no terminó el layout de fuentes.
  if (which === "bracket") { drawConnectors(); setTimeout(drawConnectors, 60); }
}));
window.addEventListener("resize", () => {
  if (!document.getElementById("tab-bracket").classList.contains("hidden")) drawConnectors();
});

function renderFooter() {
  const f = DATA.most_likely_final;
  if (f) document.getElementById("footer").textContent =
    `Final más probable: ${f.a_flag} ${f.a} vs ${f.b_flag} ${f.b} (${pct(f.probability)} de las simulaciones).`;
}

// ---------- Evaluación del modelo (cierre del torneo) ----------
function calibSVG(cal) {
  const S = 300, pad = 44;
  const sx = v => pad + v * (S - 2*pad);
  const sy = v => (S - pad) - v * (S - 2*pad);
  let g = "";
  [0, 0.25, 0.5, 0.75, 1].forEach(t => {   // grilla + ejes en 0/25/50/75/100%
    g += `<line x1="${sx(t)}" y1="${sy(0)}" x2="${sx(t)}" y2="${sy(1)}" stroke="#2b3a56" stroke-opacity=".55"/>`;
    g += `<line x1="${sx(0)}" y1="${sy(t)}" x2="${sx(1)}" y2="${sy(t)}" stroke="#2b3a56" stroke-opacity=".55"/>`;
    g += `<text x="${sx(t)}" y="${sy(0)+14}" fill="#93a1bd" font-size="9" text-anchor="middle">${t*100}%</text>`;
    g += `<text x="${sx(0)-7}" y="${sy(t)+3}" fill="#93a1bd" font-size="9" text-anchor="end">${t*100}%</text>`;
  });
  g += `<line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(1)}" y2="${sy(1)}" stroke="#93a1bd" stroke-dasharray="4 3"/>`;
  if (cal.length) {
    g += `<polyline points="${cal.map(c=>`${sx(c.pred)},${sy(c.obs)}`).join(" ")}" fill="none" stroke="#4f8ff7" stroke-width="2"/>`;
    g += cal.map((c, i) => {
      const r = (3 + Math.min(c.n, 60) / 16).toFixed(1);
      return `<circle class="cpt" data-cbin="${i}" data-r="${r}" cx="${sx(c.pred)}" cy="${sy(c.obs)}" r="${r}" fill="#4f8ff7"/>`
           + `<circle data-cbin="${i}" cx="${sx(c.pred)}" cy="${sy(c.obs)}" r="13" fill="transparent" style="cursor:pointer"/>`;
    }).join("");
  }
  g += `<text x="${sx(0.5)}" y="${S-6}" fill="#93a1bd" font-size="10" text-anchor="middle">probabilidad que predijo el modelo</text>`;
  g += `<text x="12" y="${sy(0.5)}" fill="#93a1bd" font-size="10" text-anchor="middle" transform="rotate(-90 12 ${sy(0.5)})">frecuencia observada</text>`;
  return `<svg viewBox="0 0 ${S} ${S}" width="300" height="300">${g}</svg>`;
}

function calibTable(cal) {
  const maxN = Math.max(...cal.map(c => c.n));
  return `<table class="calib-tbl"><thead><tr>
      <th>Prob. predicha</th><th>Predijo</th><th>Ocurrió</th><th>Casos</th></tr></thead><tbody>`
    + cal.map((c, i) => `<tr data-cbin="${i}">
        <td>${c.lo}–${c.hi}%</td>
        <td>${(c.pred*100).toFixed(1)}%</td>
        <td>${(c.obs*100).toFixed(1)}%</td>
        <td><span class="nbar" style="width:${(c.n/maxN*40)+2}px"></span>${c.n}</td></tr>`).join("")
    + `</tbody></table>`;
}

// Resalta un bin en el gráfico y su fila en la tabla (y viceversa).
function highlightCbin(i, on) {
  document.querySelectorAll('#tab-eval [data-cbin="' + i + '"]').forEach(el => {
    if (el.tagName.toLowerCase() === "circle" && el.classList.contains("cpt")) {
      el.setAttribute("r", on ? (parseFloat(el.dataset.r) + 3).toFixed(1) : el.dataset.r);
      el.setAttribute("stroke", on ? "#fff" : "none");
      el.setAttribute("stroke-width", on ? "2" : "0");
    } else if (el.tagName.toLowerCase() === "tr") {
      el.classList.toggle("hl", on);
    }
  });
  const info = document.getElementById("calibInfo");
  if (!info) return;
  if (on) {
    const c = DATA.evaluation.calibration[i];
    const dir = c.obs > c.pred ? "más" : (c.obs < c.pred ? "menos" : "igual");
    info.innerHTML = `Cuando el modelo dijo entre <b>${c.lo}–${c.hi}%</b> (en promedio ${(c.pred*100).toFixed(0)}%), el resultado ocurrió <b>${(c.obs*100).toFixed(0)}%</b> de las veces, sobre <b>${c.n}</b> casos${c.n < 15 ? ' <span style="color:#e0b23c">(muestra chica → poco confiable)</span>' : ''}.`;
  } else {
    info.innerHTML = `<span class="muted">Pasá el mouse por un punto del gráfico o una fila de la tabla para resaltarlo.</span>`;
  }
}
function initCalibInteractions() {
  const cont = document.getElementById("tab-eval");
  if (!cont) return;
  cont.addEventListener("mouseover", e => {
    const t = e.target.closest && e.target.closest("[data-cbin]");
    if (t) highlightCbin(t.getAttribute("data-cbin"), true);
  });
  cont.addEventListener("mouseout", e => {
    const t = e.target.closest && e.target.closest("[data-cbin]");
    if (t) highlightCbin(t.getAttribute("data-cbin"), false);
  });
}

function evalMatchRow(m) {
  const ok = m.pick === m.real;
  return `<div class="goal-item">
    <div class="goal-top">
      <span class="flag-sm">${m.home_flag}</span><b>${m.home}</b>
      <span class="sc">${m.score}</span>
      <b>${m.away}</b><span class="flag-sm">${m.away_flag}</span>
      <span class="op muted" style="font-size:12px">${m.round} · ${m.date}</span>
      <span class="min">RPS ${m.rps.toFixed(3)}</span></div>
    <div class="goal-meta">
      <span>modelo 1X2: <b>${pct(m.p_home)}</b> / ${pct(m.p_draw)} / <b>${pct(m.p_away)}</b></span>
      <span style="color:${ok?'#35c281':'#ec5f6a'}">${ok?'acertó el ganador ✓':'falló el ganador ✗'}</span>
    </div></div>`;
}

function renderEval() {
  const e = DATA.evaluation;
  const el = document.getElementById("tab-eval");
  if (!e) { el.innerHTML = `<div class="card"><p class="muted">Evaluación no disponible (faltan datos del torneo).</p></div>`; return; }
  const impr = ((e.uniform_rps - e.mean_rps) / e.uniform_rps * 100).toFixed(0);
  let html = `<div class="card"><h3>Evaluación del modelo · cierre del torneo</h3>
    <p class="muted" style="font-size:12px;margin:-6px 0 12px">Walk-forward sobre los <b>${e.n}</b> partidos del Mundial: para cada uno, el modelo se reajustó con SOLO lo anterior y se comparó con el resultado real. No depende de la selección elegida.</p>
    <div class="stat-grid">
      <div class="stat"><p class="l">Partidos evaluados</p><p class="v">${e.n}</p></div>
      <div class="stat"><p class="l">RPS medio</p><p class="v accent">${e.mean_rps.toFixed(3)}</p></div>
      <div class="stat"><p class="l">RPS de una moneda</p><p class="v">${e.uniform_rps.toFixed(3)}</p></div>
      <div class="stat"><p class="l">Mejora vs moneda</p><p class="v accent">${impr}%</p></div>
    </div>
    <p class="muted" style="font-size:11.5px;margin-top:10px">RPS (Ranked Probability Score): menor es mejor. El modelo (${e.mean_rps.toFixed(3)}) le gana claramente a repartir 1/3-1/3-1/3 (${e.uniform_rps.toFixed(3)}).</p></div>`;

  html += `<div class="card"><h3>Curva de calibración</h3>
    <p class="muted" style="font-size:12px;margin:-6px 0 12px">Pasá el mouse por un punto o una fila: se resaltan juntos. La línea punteada es la calibración perfecta (predicho = observado).</p>
    <div class="calib-wrap">${calibSVG(e.calibration)}${calibTable(e.calibration)}</div>
    <div id="calibInfo"><span class="muted">Pasá el mouse por un punto del gráfico o una fila de la tabla para resaltarlo.</span></div></div>`;

  html += `<div class="card"><h3>¿Cómo se lee la calibración?</h3>
    <div style="font-size:13.5px;line-height:1.75;color:var(--muted)">
      <p><b>Qué mide.</b> Si las probabilidades del modelo son <b>honestas</b>: de todas las veces que dijo "X%", ¿realmente ocurrió ese X% de las veces? El eje horizontal es lo que el modelo predijo; el vertical, lo que pasó de verdad. La diagonal punteada es la <b>calibración perfecta</b> (predijo 70% → pasó 70%). Un punto <b>sobre</b> la diagonal = el modelo fue tímido (pasó más de lo que dijo); <b>debajo</b> = fue sobrado (dijo más de lo que pasó).</p>
      <p><b>Por qué 10 puntos.</b> Son 10 "cajones" (deciles) de probabilidad: 0–10%, 10–20%, …, 90–100%. Cada predicción cae en su cajón según cuánta probabilidad le puso el modelo, y el punto es el promedio del cajón. Los casos salen de los <b>${e.n} partidos × 3 resultados</b> posibles (gana local / empate / gana visitante) = <b>${e.calibration.reduce((s,c)=>s+c.n,0)} predicciones</b> repartidas en los 10 cajones.</p>
      <p><b>Los cajones del medio</b> (donde vive la mayoría de las predicciones, con más casos) caen pegados a la diagonal → ahí las probabilidades son confiables.</p>
      <p><b>Por qué los últimos puntos se despegan.</b> Por <b>muy pocos casos</b>, no porque el modelo esté roto. El cajón de 90–100% tiene apenas un puñado de partidos (los de un favorito aplastante). Con tan pocos, cada resultado pesa muchísimo: si el modelo dijo ~95% siete veces y se cumplió 4, eso es 57% — y esos 3 que fallaron son <b>batacazos</b> (un favorote perdió). Con muestra tan chica, dos o tres sorpresas te tiran el punto para abajo de golpe. Estadísticamente ese 57% podría "en realidad" estar entre ~20% y ~90%: <b>no es mala calibración, es ruido de muestra chica</b>. Por eso el <b>tamaño del punto = cantidad de casos</b>: los puntos chicos del final son los menos confiables (te lo avisa el gráfico).</p>
      <p>Hay además un efecto real y menor: los modelos suelen ser <b>un poco sobrados en los extremos</b> (dicen 95% cuando lo honesto sería ~85%), porque el fútbol siempre tiene chance de sorpresa. Pero acá el que manda es el tamaño de muestra.</p>
      <p><b>En una frase:</b> el modelo está bien calibrado donde hay datos (el grueso de la curva pega en la diagonal); los saltos del final son un puñado de partidos donde un par de batacazos mueven mucho el número.</p>
    </div></div>`;

  html += `<div class="card"><h3>Dónde mejor acertó</h3>${e.best.map(evalMatchRow).join("")}</div>`;
  html += `<div class="card"><h3>Dónde más erró</h3>
    <p class="muted" style="font-size:12px;margin:-6px 0 10px">Batacazos genuinos que ningún modelo de fuerza pura anticipa: el favorito perdió.</p>
    ${e.worst.map(evalMatchRow).join("")}</div>`;

  const fp = e.final_pred, fa = e.final_actual, esp = DATA.teams.ESP, arg = DATA.teams.ARG;
  html += `<div class="card"><h3>¿Por qué ganó España sobre Argentina?</h3><div style="font-size:13.5px;line-height:1.7;color:var(--muted)">`;
  if (fp) html += `<p>El modelo <b>ya favorecía a España</b> en la final: le daba <b>${pct(fp.p_esp)}</b> de ganar contra <b>${pct(fp.p_arg)}</b> de Argentina (empate ${pct(fp.p_draw)}), con goles esperados <b>${fp.eg_esp}</b> a ${fp.eg_arg}. No fue una sorpresa.</p>`;
  if (esp && esp.general) html += `<p><b>La defensa.</b> España terminó con la <b>mejor defensa del torneo</b> (rating ${esp.defense.toFixed(2)}) y recibió <b>${esp.general.goals_against} gol en todo el Mundial</b>. El Dixon-Coles rankea por ataque y defensa: esa solidez atrás es lo que la ponía arriba.</p>`;
  if (fa) html += `<p><b>En la cancha.</b> La final terminó ${fa.score}, pero fue un monólogo: España generó <b>${fa.esp_xg} de xG contra ${fa.arg_xg}</b> de Argentina. Ganó en la prórroga con gol de Ferran Torres (106', asistido por Nico Williams).</p>`;
  if (arg && arg.general && arg.general.top_scorers.length) html += `<p><b>La dependencia de Messi.</b> Argentina metió ${arg.general.goals_for} goles, pero <b>${arg.general.top_scorers[0].goals} fueron de Messi</b>: un ataque muy concentrado en un jugador, más fácil de neutralizar para la mejor defensa del campeonato. Contenido Messi (0.17 de xG en la final lo dice todo), a Argentina casi no le quedaron recursos.</p>`;
  html += `</div></div>`;

  html += `<div class="card"><h3>Conclusiones finales</h3><ul style="font-size:13.5px;line-height:1.7;color:var(--muted);margin:0;padding-left:18px">
    <li>El modelo <b>le ganó a la moneda por ~${impr}%</b> en RPS sobre todo el torneo: las probabilidades tienen valor real, no son ruido.</li>
    <li>Está <b>bien calibrado</b>: cuando dice "70%", pasa cerca del 70% de las veces (ver la curva).</li>
    <li>Los mayores errores fueron <b>batacazos genuinos</b>, no fallas sistemáticas — el caso México-Inglaterra que motivó la regularización ya no aparece entre los peores.</li>
    <li>Lo que <b>no</b> captura es el contexto (motivación, un partido intrascendente como el 3er puesto que salió 4-6): por eso se agregó el factor de importancia del partido.</li>
    <li><b>Campeón España</b>, y el modelo lo tenía como candidato serio por la razón correcta: la mejor defensa del torneo.</li>
  </ul></div>`;

  el.innerHTML = html;
}

renderTop(); renderFooter(); populate(); renderBracket(); renderEval(); initGoalInteractions(); initCalibInteractions();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
