"""
Descarga (con caché) las estadísticas por jugador de cada partido del Mundial
2026 desde FBref: goles, asistencias, tarjetas amarillas/rojas, minutos y
posición, por jugador y por partido. Es la materia prima del tab "General" del
dashboard (goleadores, tarjetas por partido, etc.).

Es un scrape lento (un pedido por partido, con rate limiting) -> se cachea en
data/raw/wc_player_stats.csv y en data/raw/wc_schedule.csv. Las corridas
siguientes usan la caché salvo que se pase --refresh.

CLI: python -m src.fetch_player_stats [--refresh]
"""
from __future__ import annotations

import re

import pandas as pd

from src.config import Config, load_config, resolve_path
from src.fetch_data import TEAM_CODE_MAP


def _to_code(name: str) -> str:
    return TEAM_CODE_MAP.get(name, name)


def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = ["_".join(c).strip("_") if isinstance(c, tuple) else c for c in df.columns]
    return df


def _stats_path(cfg: Config):
    return resolve_path(cfg.data.raw_dir) / "wc_player_stats.csv"


def _schedule_path(cfg: Config):
    return resolve_path(cfg.data.raw_dir) / "wc_schedule.csv"


def fetch_schedule(cfg: Config) -> pd.DataFrame:
    """Calendario del torneo: game_id, fecha, ronda, local, visitante, marcador,
    sede y flag neutral. Sirve para dar contexto a las stats por jugador."""
    import soccerdata as sd

    reader = sd.FBref(leagues=cfg.data.fbref["leagues"], seasons=cfg.data.fbref["seasons"])
    sched = reader.read_schedule().reset_index()
    rows = []
    for _, m in sched.iterrows():
        gid = m.get("game_id")
        if pd.isna(gid):
            continue
        score = str(m.get("score", ""))
        gh = ga = None
        # El marcador puede venir como "2–1" o, en penales, "(3) 1–1 (4)".
        # Nos quedamos con los goles de juego (primeros dos números fuera de
        # paréntesis): sacamos los "(n)" de penales antes de extraer dígitos.
        core = re.sub(r"\(\d+\)", "", score)
        parts = re.findall(r"\d+", core)
        if len(parts) >= 2:
            gh, ga = int(parts[0]), int(parts[1])
        venue = str(m.get("venue", ""))
        rows.append({
            "game_id": gid, "date": m["date"], "round": m.get("round"),
            "home": _to_code(m["home_team"]), "away": _to_code(m["away_team"]),
            "home_goals": gh, "away_goals": ga,
            "venue": venue.replace(" (Neutral Site)", ""),
            "neutral": "Neutral" in venue,
        })
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df


def fetch_player_stats(cfg: Config, game_ids: list[str]) -> pd.DataFrame:
    import soccerdata as sd

    reader = sd.FBref(leagues=cfg.data.fbref["leagues"], seasons=cfg.data.fbref["seasons"])
    frames = []
    for i, gid in enumerate(game_ids, 1):
        try:
            df = reader.read_player_match_stats(stat_type="summary", match_id=gid).reset_index()
        except Exception as exc:  # noqa: BLE001 - un partido que falle no debe tirar todo
            print(f"[player_stats] ({i}/{len(game_ids)}) falló {gid}: {exc!r}")
            continue
        frames.append(_flatten(df))
        print(f"[player_stats] ({i}/{len(game_ids)}) ok {gid}")
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["team"] = out["team"].map(_to_code)
    keep = ["game_id", "team", "player", "pos", "min",
            "Performance_Gls", "Performance_Ast", "Performance_CrdY", "Performance_CrdR"]
    keep = [c for c in keep if c in out.columns]
    return out[keep]


def load_cached(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devuelve (player_stats, schedule) desde la caché, o DataFrames vacíos."""
    sp, cp = _stats_path(cfg), _schedule_path(cfg)
    stats = pd.read_csv(sp) if sp.exists() else pd.DataFrame()
    sched = pd.read_csv(cp, parse_dates=["date"]) if cp.exists() else pd.DataFrame()
    return stats, sched


def run(cfg: Config, refresh: bool = False, full: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """refresh=False: usa caché. refresh=True: baja solo los partidos jugados
    que faltan en la caché (incremental). full=True: re-baja todo desde cero."""
    sp, cp = _stats_path(cfg), _schedule_path(cfg)
    if sp.exists() and cp.exists() and not refresh:
        print(f"[player_stats] usando caché ({sp.name}, {cp.name}); --refresh para actualizar.")
        return load_cached(cfg)

    print("[player_stats] trayendo calendario del torneo...")
    sched = fetch_schedule(cfg)
    played = sched[sched["home_goals"].notna()]
    all_ids = played["game_id"].dropna().tolist()

    cached_stats = pd.DataFrame()
    have_ids = set()
    if sp.exists() and not full:
        cached_stats = pd.read_csv(sp)
        have_ids = set(cached_stats["game_id"].unique())
    missing = [g for g in all_ids if g not in have_ids]

    if not missing:
        print("[player_stats] la caché ya tiene todos los partidos jugados; nada que bajar.")
        sched.to_csv(cp, index=False)
        return cached_stats, sched

    print(f"[player_stats] {len(missing)} partido(s) nuevo(s) a bajar "
          f"(de {len(all_ids)} jugados; {len(have_ids)} ya en caché)...")
    new_stats = fetch_player_stats(cfg, missing)
    if new_stats.empty and cached_stats.empty:
        print("[player_stats] no se pudo traer ninguna stat de jugador.")
        return new_stats, sched

    stats = pd.concat([cached_stats, new_stats], ignore_index=True) if not cached_stats.empty else new_stats
    sp.parent.mkdir(parents=True, exist_ok=True)
    stats.to_csv(sp, index=False)
    sched.to_csv(cp, index=False)
    print(f"[player_stats] cacheado: {len(stats)} filas jugador-partido, {len(sched)} partidos.")
    return stats, sched


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Descarga stats por jugador del Mundial 2026.")
    parser.add_argument("--refresh", action="store_true",
                         help="Baja incrementalmente solo los partidos jugados que faltan.")
    parser.add_argument("--full", action="store_true",
                         help="Re-baja todos los partidos desde cero (ignora la caché).")
    args = parser.parse_args()
    cfg = load_config()
    run(cfg, refresh=args.refresh or args.full, full=args.full)


if __name__ == "__main__":
    main()
