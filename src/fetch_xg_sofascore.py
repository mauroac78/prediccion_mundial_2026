"""
Descarga xG por partido del Mundial 2026 desde Sofascore (torneo 16, temporada
58210), usando la sesión tls-client de `soccerdata.Sofascore` que sortea el
Cloudflare de la API (api.sofascore.com responde 403 a requests plano).

FBref no publica xG para selecciones (verificado); Sofascore sí. Este módulo
baja, para cada partido finalizado del Mundial: fecha, equipos, goles y xG de
cada lado, y lo guarda en data/raw/wc_xg_sofascore.csv con códigos de 3 letras.

Después, merge_xg_into_cache() lo inyecta en data/cache/matches.parquet (rellena
home_xg/away_xg de los partidos del Mundial), para poder ajustar el modelo con
signal.mode = blend | xg.

CLI:
  python -m src.fetch_xg_sofascore            # baja el xG y lo cachea
  python -m src.fetch_xg_sofascore --merge    # además lo mete en matches.parquet
"""
from __future__ import annotations

import json
import time

import pandas as pd

from src.config import Config, load_config, resolve_path

_TOURNAMENT = 16       # FIFA World Cup en Sofascore
_SEASON_2026 = 58210

# Nombres de Sofascore -> código de 3 letras. Se completó a partir de los
# nombres reales que devuelve la API (se avisa por consola si aparece uno nuevo).
_SOFA_CODE = {
    "Brazil": "BRA", "Norway": "NOR", "Mexico": "MEX", "England": "ENG",
    "France": "FRA", "Paraguay": "PAR", "Canada": "CAN", "Morocco": "MAR",
    "Portugal": "POR", "Spain": "ESP", "USA": "USA", "Belgium": "BEL",
    "Argentina": "ARG", "Egypt": "EGY", "Switzerland": "SUI", "Colombia": "COL",
    "Germany": "GER", "Netherlands": "NED", "Japan": "JPN", "Sweden": "SWE",
    "Croatia": "CRO", "Austria": "AUT", "Senegal": "SEN", "Ghana": "GHA",
    "Algeria": "ALG", "Cape Verde": "CPV", "Cabo Verde": "CPV", "Ecuador": "ECU",
    "South Africa": "RSA", "South Korea": "KOR", "Korea Republic": "KOR",
    "Czechia": "CZE", "Czech Republic": "CZE", "Australia": "AUS",
    "Bosnia & Herzegovina": "BIH", "Bosnia and Herzegovina": "BIH",
    "DR Congo": "COD", "Congo DR": "COD", "Ivory Coast": "CIV", "Côte d'Ivoire": "CIV",
    "Uruguay": "URU", "Saudi Arabia": "KSA", "Qatar": "QAT", "Iran": "IRN",
    "IR Iran": "IRN", "Iraq": "IRQ", "Jordan": "JOR", "Uzbekistan": "UZB",
    "New Zealand": "NZL", "Haiti": "HAI", "Panama": "PAN", "Curaçao": "CUW",
    "Curacao": "CUW", "Scotland": "SCO", "Tunisia": "TUN", "Türkiye": "TUR",
    "Turkey": "TUR",
}


def _reader():
    import soccerdata as sd
    # cualquier liga válida sirve: solo usamos su sesión tls-client / .get().
    return sd.Sofascore(leagues="INT-European Championship", seasons=2024)


def _get_json(reader, path: str) -> dict:
    from soccerdata.sofascore import SOFASCORE_API
    raw = reader.get(SOFASCORE_API + path, None).read().decode("utf-8", "ignore")
    return json.loads(raw)


def _all_events(reader) -> list[dict]:
    events = []
    for page in range(0, 12):  # 12 páginas cubre de sobra los ~104 partidos
        try:
            data = _get_json(reader, f"unique-tournament/{_TOURNAMENT}/season/{_SEASON_2026}/events/last/{page}")
        except Exception:  # noqa: BLE001
            break
        ev = data.get("events", [])
        if not ev:
            break
        events.extend(ev)
        if not data.get("hasNextPage", False):
            break
        time.sleep(0.4)
    return events


def _match_xg(reader, event_id: int) -> tuple[float, float] | None:
    try:
        st = _get_json(reader, f"event/{event_id}/statistics")
    except Exception:  # noqa: BLE001
        return None
    for grp in st.get("statistics", []):
        if grp.get("period") != "ALL":
            continue
        for g in grp.get("groups", []):
            for item in g.get("statisticsItems", []):
                if "xpected" in item.get("name", ""):
                    try:
                        return float(item["home"]), float(item["away"])
                    except (KeyError, ValueError, TypeError):
                        return None
    return None


def fetch(cfg: Config) -> pd.DataFrame:
    reader = _reader()
    print("[xg] bajando lista de partidos del Mundial 2026 (Sofascore)...")
    events = _all_events(reader)
    finished = [e for e in events if e.get("status", {}).get("type") == "finished"]
    print(f"[xg] {len(finished)} partidos finalizados; bajando xG uno por uno...")

    rows, unmapped = [], set()
    for i, e in enumerate(finished, 1):
        hn, an = e["homeTeam"]["name"], e["awayTeam"]["name"]
        hc, ac = _SOFA_CODE.get(hn), _SOFA_CODE.get(an)
        if hc is None:
            unmapped.add(hn)
        if ac is None:
            unmapped.add(an)
        xg = _match_xg(reader, e["id"])
        if xg is None or hc is None or ac is None:
            continue
        ts = e.get("startTimestamp")
        date = pd.to_datetime(ts, unit="s") if ts else pd.NaT
        # OJO: en partidos definidos por penales, Sofascore mete los penales
        # dentro de 'current' (ej. Alemania 1-1 Paraguay, 3-4 pen -> current
        # 4-5). Los goles de JUEGO son current - penales; el shootout no cuenta
        # como goles para el Poisson.
        hs_, as_ = e["homeScore"], e["awayScore"]
        hp = int(hs_["penalties"]) if hs_.get("penalties") is not None else 0
        ap = int(as_["penalties"]) if as_.get("penalties") is not None else 0
        rows.append({
            "date": date.strftime("%Y-%m-%d") if pd.notna(date) else None,
            "home": hc, "away": ac,
            "home_goals": int(hs_["current"]) - hp,
            "away_goals": int(as_["current"]) - ap,
            "home_xg": round(xg[0], 2), "away_xg": round(xg[1], 2),
        })
        if i % 15 == 0:
            print(f"[xg]   {i}/{len(finished)}...")
        time.sleep(0.3)

    if unmapped:
        print(f"[xg] AVISO: nombres sin mapear (se ignoraron): {sorted(unmapped)}")
    df = pd.DataFrame(rows)
    out = resolve_path(cfg.data.raw_dir) / "wc_xg_sofascore.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[xg] guardado {out} con {len(df)} partidos con xG.")
    return df


def merge_xg_into_cache(cfg: Config) -> int:
    """Inyecta el xG de Sofascore en data/cache/matches.parquet, emparejando por
    fecha + par de equipos (sin importar el orden local/visitante). Devuelve la
    cantidad de partidos actualizados."""
    xg_path = resolve_path(cfg.data.raw_dir) / "wc_xg_sofascore.csv"
    cache_path = resolve_path(cfg.data.cache_dir) / "matches.parquet"
    xg = pd.read_csv(xg_path)
    matches = pd.read_parquet(cache_path)
    matches["date"] = pd.to_datetime(matches["date"])
    xg["date"] = pd.to_datetime(xg["date"])

    # Emparejar por par de equipos con tolerancia de fecha (±2 días): Sofascore
    # y FBref pueden diferir por zona horaria, así se evita tratar el mismo
    # partido como nuevo y duplicarlo.
    by_pair = {}
    for i, m in matches.iterrows():
        by_pair.setdefault(frozenset((m["home"], m["away"])), []).append((i, m["date"]))

    hosts = {"MEX", "USA", "CAN"}
    updated = 0
    new_rows = []
    for _, r in xg.iterrows():
        pair = frozenset((r["home"], r["away"]))
        cand = [(i, d) for i, d in by_pair.get(pair, []) if abs((d - r["date"]).days) <= 2]
        if cand:
            i = min(cand, key=lambda t: abs((t[1] - r["date"]).days))[0]
            if matches.at[i, "home"] == r["home"]:
                matches.at[i, "home_xg"], matches.at[i, "away_xg"] = r["home_xg"], r["away_xg"]
            else:
                matches.at[i, "home_xg"], matches.at[i, "away_xg"] = r["away_xg"], r["home_xg"]
            updated += 1
        else:
            new_rows.append({
                "date": r["date"], "home": r["home"], "away": r["away"],
                "home_goals": int(r["home_goals"]), "away_goals": int(r["away_goals"]),
                "home_xg": r["home_xg"], "away_xg": r["away_xg"],
                "neutral": r["home"] not in hosts, "source": "sofascore",
            })

    if new_rows:
        matches = pd.concat([matches, pd.DataFrame(new_rows)], ignore_index=True)
        matches = matches.sort_values("date").reset_index(drop=True)

    matches.to_parquet(cache_path)
    print(f"[xg] matches.parquet: {updated} partidos con xG actualizado, "
          f"{len(new_rows)} partidos nuevos agregados (total {len(matches)}).")
    return updated


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Baja xG del Mundial 2026 desde Sofascore.")
    parser.add_argument("--merge", action="store_true",
                         help="Además, inyecta el xG en data/cache/matches.parquet.")
    args = parser.parse_args()
    cfg = load_config()
    fetch(cfg)
    if args.merge:
        merge_xg_into_cache(cfg)


if __name__ == "__main__":
    main()
