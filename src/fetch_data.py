"""
Descarga (con caché) del historial de partidos usado para ajustar el modelo.

Estrategia:
1. Si existe caché unificada (data/cache/matches.parquet) y no se pide refresh,
   se usa directamente -> cero llamadas de red en corridas normales.
2. Si no hay caché o se pide --refresh, se intenta scrapear la fuente
   configurada (FBref/Understat/Sofascore vía `soccerdata`).
3. Si el scraping falla (red, bloqueo anti-bot, certificado, etc.) se cae,
   de forma obligatoria, al CSV manual (data/manual_matches.csv).

Esquema unificado de salida:
    date (datetime64), home (str, código 3 letras), away (str),
    home_goals (int), away_goals (int), home_xg (float), away_xg (float),
    neutral (bool), source (str)
"""
from __future__ import annotations

import os
import ssl
import warnings
from pathlib import Path

import pandas as pd

from src.config import Config, resolve_path

# Normalización de nombres de selección -> código de 3 letras. Cubre los 48
# equipos reales del Mundial 2026 tal como los devuelve FBref (confirmado
# empíricamente contra `read_team_match_stats`, no adivinado) más algunos
# alias/variantes comunes. Los rivales de eliminatorias que no clasificaron
# (ej. Somalia, Mozambique) no están mapeados a propósito: no hace falta un
# código prolijo para ellos, `_normalize_team` deja el nombre de FBref tal
# cual si no está en este diccionario.
TEAM_CODE_MAP = {
    "Algeria": "ALG", "Argentina": "ARG", "Australia": "AUS", "Austria": "AUT",
    "Belgium": "BEL", "Bosnia–Herz": "BIH", "Bosnia and Herzegovina": "BIH",
    "Brazil": "BRA", "Cabo Verde": "CPV", "Cape Verde": "CPV", "Canada": "CAN",
    "Colombia": "COL", "Congo DR": "COD", "DR Congo": "COD", "Croatia": "CRO",
    "Curaçao": "CUW", "Curacao": "CUW", "Czechia": "CZE",
    "Côte d'Ivoire": "CIV", "Cote d'Ivoire": "CIV", "Ivory Coast": "CIV",
    "Ecuador": "ECU", "Egypt": "EGY", "England": "ENG", "France": "FRA",
    "Germany": "GER", "Ghana": "GHA", "Haiti": "HAI", "IR Iran": "IRN",
    "Iran": "IRN", "Iraq": "IRQ", "Japan": "JPN", "Jordan": "JOR",
    "Korea Republic": "KOR", "South Korea": "KOR", "Mexico": "MEX",
    "Morocco": "MAR", "Netherlands": "NED", "New Zealand": "NZL",
    "Norway": "NOR", "Panama": "PAN", "Paraguay": "PAR", "Portugal": "POR",
    "Qatar": "QAT", "Saudi Arabia": "KSA", "Scotland": "SCO", "Senegal": "SEN",
    "South Africa": "RSA", "Spain": "ESP", "Sweden": "SWE",
    "Switzerland": "SUI", "Tunisia": "TUN", "Türkiye": "TUR", "Turkiye": "TUR",
    "Turkey": "TUR", "United States": "USA", "USA": "USA", "Uruguay": "URU",
    "Uzbekistan": "UZB",
}

UNIFIED_COLUMNS = ["date", "home", "away", "home_goals", "away_goals",
                   "home_xg", "away_xg", "neutral", "source"]


def _normalize_team(name: str) -> str:
    return TEAM_CODE_MAP.get(name, name)


def _configure_network(cfg: Config) -> None:
    """Aplica proxy/SSL/CA-bundle del config.yaml vía variables de entorno,
    que es lo que respetan requests/cloudscraper (usados por soccerdata)."""
    req = cfg.data.request
    if not req.get("trust_env", True):
        # Evita que requests/soccerdata levanten HTTP_PROXY/HTTPS_PROXY del shell.
        for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            os.environ.pop(var, None)
        os.environ["REQUESTS_TRUST_ENV"] = "0"

    if req.get("proxy"):
        os.environ["HTTP_PROXY"] = req["proxy"]
        os.environ["HTTPS_PROXY"] = req["proxy"]

    if req.get("ca_bundle"):
        os.environ["REQUESTS_CA_BUNDLE"] = req["ca_bundle"]
        os.environ["SSL_CERT_FILE"] = req["ca_bundle"]

    if not req.get("verify_ssl", True):
        warnings.warn(
            "verify_ssl=false: se deshabilita la verificación de certificados. "
            "Usar solo detrás de un proxy corporativo de confianza.",
            stacklevel=2,
        )
        os.environ["CURL_CA_BUNDLE"] = ""
        os.environ["PYTHONHTTPSVERIFY"] = "0"
        try:
            ssl._create_default_https_context = ssl._create_unverified_context
        except AttributeError:
            pass


def _cache_path(cfg: Config) -> Path:
    return resolve_path(cfg.data.cache_dir) / "matches.parquet"


def _raw_path(cfg: Config, source: str) -> Path:
    return resolve_path(cfg.data.raw_dir) / f"{source}_raw.parquet"


def load_manual_csv(cfg: Config) -> pd.DataFrame:
    path = resolve_path(cfg.data.manual_csv_fallback)
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el CSV de fallback en {path}. Es obligatorio para "
            "poder correr sin red (ver README, sección Datos)."
        )
    df = pd.read_csv(path, comment="#")
    required = {"date", "home", "away", "home_goals", "away_goals",
                "home_xg", "away_xg", "neutral"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"El CSV manual {path} no tiene las columnas: {missing}")
    df["date"] = pd.to_datetime(df["date"])
    df["neutral"] = df["neutral"].astype(bool)
    df["source"] = "manual_csv"
    return df[UNIFIED_COLUMNS]


def _fetch_fbref(cfg: Config) -> pd.DataFrame:
    """Trae, por selección, todo su historial bajo la campaña de Mundial 2026
    en FBref: eliminatorias + amistosos + fase de grupos + eliminación directa
    jugada hasta la fecha (confirmado empíricamente: para 'INT-World Cup' esto
    incluye 'First round'/'Second round'/... de clasificación, 'Friendlies
    (M)' y las rondas del torneo). Cada partido aparece dos veces (una fila
    por selección); se deduplica emparejando por el ID de partido embebido en
    la URL de match_report.

    Nota sobre xG: se probó `read_team_match_stats` con stat_type='schedule'
    y 'shooting' para estas competiciones y NINGUNA trae una columna de xG
    para selecciones (a diferencia de las ligas de clubes top-5, que sí la
    tienen). Se deja home_xg/away_xg en NaN; el modo 'blend' de signal.mode
    degrada automáticamente a goles reales en ese caso (ver features.py)."""
    import soccerdata as sd

    src_cfg = cfg.data.fbref
    reader = sd.FBref(leagues=src_cfg["leagues"], seasons=src_cfg["seasons"])
    team_sched = reader.read_team_match_stats(stat_type="schedule", opponent_stats=False)
    team_sched = team_sched.reset_index()
    team_sched = team_sched.dropna(subset=["GF", "GA", "match_report"])
    team_sched["game_id"] = team_sched["match_report"].str.extract(r"/matches/([0-9a-f]+)/")
    # En partidos definidos por penales FBref anota GF/GA como "1 (4)" (goles en
    # los 90'+prórroga, con los penales entre paréntesis) -> nos quedamos con
    # el número de goles de juego, los penales no cuentan para el ajuste Poisson.
    team_sched["GF"] = team_sched["GF"].astype(str).str.extract(r"(\d+)").astype(int)
    team_sched["GA"] = team_sched["GA"].astype(str).str.extract(r"(\d+)").astype(int)

    rows = []
    for game_id, group in team_sched.groupby("game_id"):
        if game_id is None or len(group) != 2:
            continue  # datos incompletos para este partido (ej. walkover) -> se descarta
        r1, r2 = group.iloc[0], group.iloc[1]
        if r1["venue"] == "Home":
            home, away = r1, r2
        elif r2["venue"] == "Home":
            home, away = r2, r1
        else:
            home, away = r1, r2  # cancha neutral, cualquier orden

        rows.append({
            "date": home["date"],
            "home": _normalize_team(home["team"]),
            "away": _normalize_team(away["team"]),
            "home_goals": int(home["GF"]),
            "away_goals": int(home["GA"]),
            "home_xg": float("nan"),
            "away_xg": float("nan"),
            "neutral": bool(home["venue"] == "Neutral"),
            "source": "fbref",
        })
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df[UNIFIED_COLUMNS]


def _fetch_understat(cfg: Config) -> pd.DataFrame:
    import soccerdata as sd

    src_cfg = cfg.data.understat
    reader = sd.Understat(leagues=src_cfg["leagues"], seasons=src_cfg["seasons"])
    schedule = reader.read_schedule().reset_index()

    rows = []
    for _, m in schedule.iterrows():
        if pd.isna(m.get("home_goals")) or pd.isna(m.get("away_goals")):
            continue
        rows.append({
            "date": m["date"],
            "home": _normalize_team(m["home_team"]),
            "away": _normalize_team(m["away_team"]),
            "home_goals": int(m["home_goals"]),
            "away_goals": int(m["away_goals"]),
            "home_xg": float(m.get("home_xg", float("nan"))),
            "away_xg": float(m.get("away_xg", float("nan"))),
            "neutral": bool(m.get("neutral", False)),
            "source": "understat",
        })
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df[UNIFIED_COLUMNS]


_FETCHERS = {"fbref": _fetch_fbref, "understat": _fetch_understat}


def _try_scrape(cfg: Config) -> pd.DataFrame | None:
    source = cfg.data.source
    fetcher = _FETCHERS.get(source)
    if fetcher is None:
        print(f"[fetch_data] Fuente '{source}' no soportada para scraping automático "
              f"(soportadas: {list(_FETCHERS)}). Se usa el CSV manual.")
        return None
    try:
        _configure_network(cfg)
        df = fetcher(cfg)
        if df.empty:
            print(f"[fetch_data] La fuente '{source}' devolvió 0 partidos. Se usa el CSV manual.")
            return None
        raw_path = _raw_path(cfg, source)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(raw_path)
        return df
    except Exception as exc:  # noqa: BLE001 - cualquier falla de red/scraping debe caer al fallback
        print(
            f"[fetch_data] Falló la descarga desde '{source}': {exc!r}\n"
            "  Causas típicas: bloqueo anti-bot del sitio (HTTP 403/429), "
            "proxy corporativo, certificado SSL, o falta de conexión.\n"
            "  Revisá config.yaml -> data.request (trust_env, proxy, ca_bundle, "
            "verify_ssl) o corré con --source manual.\n"
            "  Usando el CSV de fallback (data/manual_matches.csv)."
        )
        return None


def get_match_history(cfg: Config, refresh: bool = False, force_manual: bool = False) -> pd.DataFrame:
    """Punto de entrada principal: devuelve el historial de partidos unificado.

    Prioridad: caché local -> scraping (si refresh=True o no hay caché) ->
    CSV manual (fallback obligatorio si el scraping falla).
    """
    cache_path = _cache_path(cfg)

    if cache_path.exists() and not refresh:
        df = pd.read_parquet(cache_path)
        return _apply_lookback(df, cfg)

    df = None
    if not force_manual and not cfg.data.get("force_manual", False):
        df = _try_scrape(cfg)
    if df is None:
        df = load_manual_csv(cfg)

    df = df.sort_values("date").drop_duplicates(subset=["date", "home", "away"]).reset_index(drop=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache_path)
    return _apply_lookback(df, cfg)


def _apply_lookback(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    months = cfg.data.lookback_months
    as_of = df["date"].max()
    cutoff = as_of - pd.DateOffset(months=months)
    return df[df["date"] >= cutoff].reset_index(drop=True)


def main() -> None:
    import argparse

    from src.config import load_config

    parser = argparse.ArgumentParser(description="Descarga/actualiza el historial de partidos.")
    parser.add_argument("--refresh", action="store_true", help="Forzar nueva descarga ignorando la caché.")
    parser.add_argument("--source", default=None, help="Sobreescribe data.source del config.yaml.")
    parser.add_argument("--force-manual", action="store_true", help="Usar directamente el CSV manual.")
    args = parser.parse_args()

    cfg = load_config()
    if args.source:
        cfg["data"]["source"] = args.source

    df = get_match_history(cfg, refresh=args.refresh, force_manual=args.force_manual)
    print(f"Historial cargado: {len(df)} partidos, de {df['date'].min().date()} a {df['date'].max().date()}.")
    print(df["source"].value_counts().to_string())


if __name__ == "__main__":
    main()
