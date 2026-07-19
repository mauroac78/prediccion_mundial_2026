"""
Detección automática de jugadores en riesgo de suspensión por tarjetas para
el próximo partido de su selección, a partir del historial de amonestaciones
por jugador en FBref. Genera SUGERENCIAS de attack/defense_multiplier para
data/injuries.csv -- no las escribe solo; hay que revisarlas y aplicarlas
(ver `python -m src.suspensions --apply`).

Reglas modeladas (regla FIFA 2026 verificada contra fuentes públicas):
- Tarjeta roja directa -> suspendido para el partido siguiente del equipo.
- 2 amarillas en partidos distintos DENTRO de la misma ventana -> suspendido
  para el partido siguiente. Ventanas 2026 (doble amnistía por el formato de
  104 partidos): fase de grupos | R32-octavos-cuartos | semis-final. Una
  amarilla de grupos NO se arrastra a la fase eliminatoria.
- La sanción se considera cumplida si el equipo ya jugó un partido después
  del que la disparó. Rojas con sanción de más de un partido (juego brusco
  grave, decisión disciplinaria) quedan fuera del alcance.
- Solo cuentan partidos de la fase final del Mundial -- eliminatorias y
  amistosos no suman.
- El impacto en attack/defense_multiplier es un heurístico simple basado en
  la participación en gol (goles + 0.5*asistencias) del jugador suspendido
  relativa al total del equipo en los partidos observados, no una estimación
  causal precisa -- no hay rating de jugador en este proyecto.

Alternativa/complemento: src/whoscored_client.py trae la lista OFICIAL de
lesionados+suspendidos por partido desde WhoScored (read_missing_players),
que además cubre lesiones que las tarjetas no pueden ver. Usar ambas y
contrastar.
"""
from __future__ import annotations

import re

import pandas as pd

from src.bracket import load_bracket
from src.config import Config, resolve_path
from src.fetch_data import TEAM_CODE_MAP

TOURNAMENT_ROUNDS = ["Group stage", "Round of 32", "Round of 16",
                     "Quarter-finals", "Semi-finals", "Final", "Third place match"]

# Códigos de posición defensiva tal como los usa FBref (no siempre "DF"/"GK"
# genérico -- probado empíricamente contra las posiciones reales del dataset:
# "CB", "RB", "DM", etc. DM se excluye a propósito: es mediocampo, no defensa).
DEFENSIVE_POS_MARKERS = ("GK", "DF", "CB", "RB", "LB", "WB")


def _to_code(name: str) -> str:
    return TEAM_CODE_MAP.get(name, name)


def _flatten_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = ["_".join(c).strip("_") if isinstance(c, tuple) else c for c in df.columns]
    return df


def _extract_game_id(match_report) -> str | None:
    if not isinstance(match_report, str):
        return None
    m = re.search(r"/matches/([0-9a-f]+)/", match_report)
    return m.group(1) if m else None


def fetch_team_card_summary(cfg: Config, teams: list[str]) -> pd.DataFrame:
    """Tarjetas agregadas por selección y partido (sin detalle de jugador),
    para filtrar qué partidos necesitan el detalle completo."""
    import soccerdata as sd

    src_cfg = cfg.data.fbref
    reader = sd.FBref(leagues=src_cfg["leagues"], seasons=src_cfg["seasons"])
    misc = reader.read_team_match_stats(stat_type="misc", opponent_stats=False).reset_index()
    misc = _flatten_cols(misc)
    misc = misc[misc["round"].isin(TOURNAMENT_ROUNDS) & misc["team"].isin(teams)].copy()
    misc["game_id"] = misc["match_report"].apply(_extract_game_id)
    misc["has_card"] = (misc["Performance_CrdY"].fillna(0) > 0) | (misc["Performance_CrdR"].fillna(0) > 0)
    misc["team"] = misc["team"].map(_to_code)  # nombres FBref -> códigos de 3 letras (bracket.yaml/injuries.csv)
    # GF/GA vienen como "1 (4)" en partidos de penales (string+int mezclados) y no se usan
    # acá -> se descartan junto con el resto de columnas irrelevantes para no romper el parquet.
    return misc[["team", "opponent", "round", "date", "game_id", "has_card",
                 "Performance_CrdY", "Performance_CrdR"]]


def fetch_player_cards(cfg: Config, game_ids: list[str]) -> pd.DataFrame:
    """Detalle CrdY/CrdR por jugador para una lista de IDs de partido."""
    import soccerdata as sd

    src_cfg = cfg.data.fbref
    reader = sd.FBref(leagues=src_cfg["leagues"], seasons=src_cfg["seasons"])
    frames = []
    for i, gid in enumerate(game_ids, 1):
        try:
            df = reader.read_player_match_stats(stat_type="summary", match_id=gid).reset_index()
        except Exception as exc:  # noqa: BLE001 - un partido que falle no debe tirar todo el proceso
            print(f"[suspensions] ({i}/{len(game_ids)}) no se pudo traer el detalle de {gid}: {exc!r}")
            continue
        frames.append(_flatten_cols(df))
        print(f"[suspensions] ({i}/{len(game_ids)}) detalle de jugadores traído para {gid}")
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not out.empty:
        out["team"] = out["team"].map(_to_code)  # nombres FBref -> códigos de 3 letras
    return out


# Ventanas de acumulación de amarillas del Mundial 2026: FIFA borra las
# amarillas al terminar la fase de grupos y de nuevo tras cuartos de final
# (amnistía doble por el formato de 104 partidos). Una amarilla de grupos NO
# se suma a una de R32 para generar suspensión.
_CARD_WINDOWS = {
    "Group stage": "grupos",
    "Round of 32": "ko-temprana", "Round of 16": "ko-temprana", "Quarter-finals": "ko-temprana",
    "Semi-finals": "ko-tardia", "Final": "ko-tardia", "Third place match": "ko-tardia",
}


def compute_suspensions(player_cards: pd.DataFrame, teams: list[str],
                         rounds_by_game: dict[str, str]) -> pd.DataFrame:
    """Aplica la regla de acumulación FIFA 2026 y devuelve, por jugador
    suspendido para el próximo partido de su equipo, el motivo y su
    participación en gol (para el heurístico de impacto).

    Reglas: roja directa -> suspendido el partido siguiente; 2 amarillas en
    partidos distintos DENTRO de la misma ventana (grupos | R32-a-cuartos |
    semis-en-adelante) -> suspendido el partido siguiente. La sanción se
    considera cumplida si el equipo ya jugó un partido después del que la
    disparó (no hace falta que el jugador haya aparecido en él). Rojas con
    sanción de más de un partido (juego brusco grave) quedan fuera del
    alcance: acá se asume siempre 1 partido.
    """
    df = player_cards[player_cards["team"].isin(teams)].copy()
    df["date"] = pd.to_datetime(df["game"].str.extract(r"^(\d{4}-\d{2}-\d{2})")[0])
    df["window"] = df["game_id"].map(rounds_by_game).map(_CARD_WINDOWS)
    df = df.sort_values(["team", "player", "date"])

    team_last_match = df.groupby("team")["date"].max()

    rows = []
    for (team, player), g in df.groupby(["team", "player"]):
        yellow_count = 0
        current_window = None
        trigger_date = None
        reason = None
        for _, row in g.iterrows():
            if row["window"] != current_window:
                current_window = row["window"]
                yellow_count = 0  # amnistía: cambio de ventana borra las amarillas
            crdy = int(row.get("Performance_CrdY", 0) or 0)
            crdr = int(row.get("Performance_CrdR", 0) or 0)
            if crdr > 0:
                trigger_date, reason, yellow_count = row["date"], "tarjeta roja", 0
            elif crdy > 0:
                yellow_count += crdy
                if yellow_count >= 2:
                    trigger_date, reason, yellow_count = row["date"], "2 amarillas acumuladas", 0

        # Pendiente solo si el disparador fue en el último partido jugado por
        # el equipo; si el equipo ya jugó otro después, la sanción se cumplió.
        if trigger_date is not None and trigger_date >= team_last_match[team]:
            rows.append({
                "team": team, "player": player, "pos": g["pos"].iloc[-1], "reason": reason,
                "goals": int(g["Performance_Gls"].fillna(0).sum()),
                "assists": int(g["Performance_Ast"].fillna(0).sum()),
                "matches_played": len(g),
            })
    return pd.DataFrame(rows)


def _next_match_id(cfg: Config, team: str) -> str | None:
    bracket = load_bracket(cfg)
    candidates = [m for m in bracket.matches.values()
                  if not m.played and team in (m.home, m.away)]
    if not candidates:
        return None
    return sorted(candidates, key=lambda m: m.date or "")[0].id


def suggest_injury_rows(cfg: Config, suspensions: pd.DataFrame, player_cards: pd.DataFrame,
                         teams: list[str]) -> pd.DataFrame:
    """Traduce cada suspensión detectada en una fila sugerida para
    injuries.csv, con un heurístico simple de impacto (ver docstring del
    módulo): no reemplaza criterio futbolístico, es un punto de partida."""
    team_involvement = (
        player_cards[player_cards["team"].isin(teams)]
        .assign(inv=lambda d: d["Performance_Gls"].fillna(0) + 0.5 * d["Performance_Ast"].fillna(0))
        .groupby("team")["inv"].sum()
    )

    rows = []
    for _, s in suspensions.iterrows():
        match_id = _next_match_id(cfg, s["team"])
        involvement = s["goals"] + 0.5 * s["assists"]
        total = team_involvement.get(s["team"], 0.0)
        share = involvement / total if total > 0 else 0.0
        atk_mult = round(max(0.80, 1 - 0.5 * share), 3)
        def_mult = 1.05 if any(p in str(s["pos"]) for p in DEFENSIVE_POS_MARKERS) else 1.0
        rows.append({
            "team": s["team"], "match_id": match_id or "",
            "attack_multiplier": atk_mult, "defense_multiplier": def_mult,
            "note": f"{s['player']} ({s['pos']}) suspendido: {s['reason']} "
                    f"[{s['goals']}g {s['assists']}a en {s['matches_played']} partidos] "
                    f"-- sugerido automáticamente, revisar",
        })
    return pd.DataFrame(rows)


def _cache_paths(cfg: Config) -> tuple:
    # CSV (no parquet): las columnas de FBref mezclan tipos entre partidos
    # normales y de penales ("1" vs "1 (4)"), lo que rompe la inferencia de
    # tipos de pyarrow. CSV no tiene ese problema y estos archivos son chicos.
    raw_dir = resolve_path(cfg.data.raw_dir)
    return raw_dir / "card_summary.csv", raw_dir / "player_cards.csv"


def run(cfg: Config, teams: list[str], refresh: bool = False) -> pd.DataFrame:
    teams_code = [_to_code(t) for t in teams]
    summary_path, cards_path = _cache_paths(cfg)

    if cards_path.exists() and summary_path.exists() and not refresh:
        print(f"[suspensions] usando caché en {cards_path} (pasar --refresh para volver a scrapear).")
        player_cards = pd.read_csv(cards_path)
        summary = pd.read_csv(summary_path)
    else:
        print(f"[suspensions] Buscando partidos con tarjetas para {len(teams)} selecciones...")
        summary = fetch_team_card_summary(cfg, teams)
        game_ids = sorted(summary.loc[summary["has_card"], "game_id"].dropna().unique())
        print(f"[suspensions] {len(game_ids)} partidos únicos con al menos una tarjeta -> "
              f"trayendo detalle por jugador (uno por uno, puede tardar varios minutos)...")
        player_cards = fetch_player_cards(cfg, game_ids)
        if player_cards.empty:
            print("[suspensions] no se pudo traer ningún detalle de jugador.")
            return pd.DataFrame()
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(summary_path, index=False)
        player_cards.to_csv(cards_path, index=False)

    rounds_by_game = summary.set_index("game_id")["round"].to_dict()
    suspensions = compute_suspensions(player_cards, teams_code, rounds_by_game)
    if suspensions.empty:
        print("[suspensions] nadie está en riesgo de suspensión para el próximo partido.")
        return pd.DataFrame()

    print(f"[suspensions] {len(suspensions)} jugador(es) en riesgo de suspensión:")
    print(suspensions.to_string(index=False))

    suggestions = suggest_injury_rows(cfg, suspensions, player_cards, teams_code)
    return suggestions


def main() -> None:
    import argparse

    from src.config import load_config

    parser = argparse.ArgumentParser(description="Detecta suspensiones por tarjetas y sugiere ajustes.")
    parser.add_argument("--teams", nargs="*", default=None,
                         help="Selecciones a chequear (default: las 16 vivas del cuadro).")
    parser.add_argument("--apply", action="store_true",
                         help="Agregar las filas sugeridas a data/injuries.csv (si no, solo se muestran).")
    parser.add_argument("--refresh", action="store_true",
                         help="Ignorar la caché de tarjetas y volver a scrapear FBref.")
    args = parser.parse_args()

    cfg = load_config()
    teams = args.teams or ["Paraguay", "France", "Canada", "Morocco", "Brazil", "Norway",
                            "Mexico", "England", "Portugal", "Spain", "United States", "Belgium",
                            "Argentina", "Egypt", "Switzerland", "Colombia"]

    suggestions = run(cfg, teams, refresh=args.refresh)
    if suggestions.empty:
        return

    out_dir = resolve_path(cfg.output.export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suggestions_path = out_dir / "suspension_suggestions.csv"
    suggestions.to_csv(suggestions_path, index=False)
    print(f"\nSugerencias exportadas a {suggestions_path}")
    print(suggestions.to_string(index=False))

    if args.apply:
        injuries_path = resolve_path(cfg.model.manual_adjustments_csv)
        existing = pd.read_csv(injuries_path, comment="#") if injuries_path.exists() else pd.DataFrame(
            columns=["team", "match_id", "attack_multiplier", "defense_multiplier", "note"])
        combined = pd.concat([existing, suggestions], ignore_index=True)
        header = (
            "# Bajas/suspensiones conocidas que el xG acumulado no captura.\n"
            "# Filas con nota 'sugerido automáticamente' vienen de src/suspensions.py\n"
            "# (tarjetas reales de FBref + heurístico de impacto simple) -- revisar antes\n"
            "# de confiar del todo, no reemplaza criterio futbolístico.\n"
        )
        with open(injuries_path, "w", encoding="utf-8") as f:
            f.write(header)
            combined.to_csv(f, index=False)
        print(f"\nAgregado a {injuries_path}.")
    else:
        print("\nCorré de nuevo con --apply para agregarlas a data/injuries.csv.")


if __name__ == "__main__":
    main()
