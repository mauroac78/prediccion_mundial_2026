"""
Descarga, por cada partido del Mundial 2026 (Sofascore), la metadata del partido
(fecha, equipos, marcador, ronda) y las TARJETAS por jugador. Sirve para que la
solapa General muestre goles + tarjetas de TODOS los partidos, sin depender de
FBref (que publica el detalle por jugador con retraso en las rondas de KO).

Escribe dos CSV en data/raw/:
  - wc_match_meta.csv : date, home, away, home_goals, away_goals, round
  - wc_cards.csv      : date, home, away, team, player, yellow, red, minute

Los goleadores/asistencias ya salen de wc_goals.csv (fetch_goals_sofascore); acá
solo se agrega lo que faltaba: tarjetas y la ronda de cada partido.

CLI:
  python -m src.fetch_match_detail_sofascore
"""
from __future__ import annotations

import time

import pandas as pd

from src.config import Config, load_config, resolve_path
from src.fetch_xg_sofascore import _reader, _get_json, _all_events, _SOFA_CODE

# Nombre de ronda de Sofascore -> etiqueta corta en español.
_ROUND_ES = {
    "Round of 32": "16avos", "Round of 16": "Octavos",
    "Quarterfinals": "Cuartos", "Quarter-finals": "Cuartos",
    "Semifinals": "Semis", "Semi-finals": "Semis",
    "Final": "Final",
    "Play-offs for 3rd place": "3er puesto", "Match for 3rd place": "3er puesto",
    "Third place": "3er puesto",
}


def _round_label(ev: dict) -> str:
    ri = ev.get("roundInfo") or {}
    name = ri.get("name")
    if name:
        return _ROUND_ES.get(name, name)
    return "Fase de grupos"   # roundInfo = {round: N} -> partido de grupos


def _meta_and_cards(reader, ev: dict) -> tuple[dict | None, list[dict]]:
    hn, an = ev["homeTeam"]["name"], ev["awayTeam"]["name"]
    hc, ac = _SOFA_CODE.get(hn), _SOFA_CODE.get(an)
    if hc is None or ac is None:
        return None, []
    ts = ev.get("startTimestamp")
    date = pd.to_datetime(ts, unit="s").strftime("%Y-%m-%d") if ts else None
    hs, as_ = ev["homeScore"], ev["awayScore"]
    hp = int(hs["penalties"]) if hs.get("penalties") is not None else 0
    ap = int(as_["penalties"]) if as_.get("penalties") is not None else 0
    meta = {
        "date": date, "home": hc, "away": ac,
        "home_goals": int(hs["current"]) - hp, "away_goals": int(as_["current"]) - ap,
        "round": _round_label(ev),
    }

    rows = []
    try:
        inc = _get_json(reader, f"event/{ev['id']}/incidents")
    except Exception:  # noqa: BLE001
        return meta, rows
    for i in inc.get("incidents", []):
        if i.get("incidentType") != "card" or i.get("rescinded"):
            continue
        cls = i.get("incidentClass")           # yellow | red | yellowRed (2da amarilla)
        player = i.get("player", {}).get("name") or i.get("playerName")
        if not player:
            continue
        rows.append({
            "date": date, "home": hc, "away": ac,
            "team": hc if i.get("isHome") else ac, "player": player,
            "yellow": 1 if cls == "yellow" else 0,
            "red": 1 if cls in ("red", "yellowRed") else 0,
            "minute": i.get("time"),
        })
    return meta, rows


def fetch(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    reader = _reader()
    print("[detail] bajando lista de partidos del Mundial 2026 (Sofascore)...")
    events = _all_events(reader)
    finished = [e for e in events if e.get("status", {}).get("type") == "finished"]
    print(f"[detail] {len(finished)} partidos finalizados; bajando ronda + tarjetas...")

    metas, cards = [], []
    for idx, e in enumerate(finished, 1):
        meta, crows = _meta_and_cards(reader, e)
        if meta:
            metas.append(meta)
        cards.extend(crows)
        if idx % 15 == 0:
            print(f"[detail]   {idx}/{len(finished)}...")
        time.sleep(0.3)

    meta_df = pd.DataFrame(metas).sort_values("date").reset_index(drop=True)
    cards_df = pd.DataFrame(cards)
    raw = resolve_path(cfg.data.raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    meta_df.to_csv(raw / "wc_match_meta.csv", index=False)
    cards_df.to_csv(raw / "wc_cards.csv", index=False)
    print(f"[detail] guardado wc_match_meta.csv ({len(meta_df)} partidos) y "
          f"wc_cards.csv ({len(cards_df)} tarjetas).")
    return meta_df, cards_df


def main() -> None:
    fetch(load_config())


if __name__ == "__main__":
    main()
