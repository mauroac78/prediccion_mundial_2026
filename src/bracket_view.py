"""
Arma la estructura de datos del cuadro de eliminación directa completo del
Mundial 2026 (dieciseisavos → final) para el tab "Cuadro" del dashboard.

Fuentes:
- Dieciseisavos (Round of 32): calendario de FBref leído de la caché local
  (con penales, formato "(3) 1–1 (4)").
- Octavos (Round of 16) y en adelante: data/bracket.yaml (equipos literales +
  resultados ya cargados) y su conectividad home_from/away_from.

Las conexiones R32→R16 se derivan automáticamente: cada equipo de un octavo es
el ganador de un dieciseisavos, así que se enlaza por ganador. Devuelve el
JSON con la forma pedida: {stages: [{name, matches: [{id, date, type, team1,
team2, winner, nextMatch}]}]}.
"""
from __future__ import annotations

import re

import pandas as pd

from src import countries
from src.bracket import Bracket, fixed_winners
from src.config import Config
from src.fetch_data import TEAM_CODE_MAP

_WEEKDAYS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
_MONTHS = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
           "agosto", "septiembre", "octubre", "noviembre", "diciembre"]

# etiqueta corta por ronda para el encabezado de cada caja
_TYPE = {"R32": "1/16", "R16": "1/8", "QF": "1/4", "SF": "SF", "F": "F"}
# etiqueta de "Ganador X" para slots todavía indefinidos
_FEED_LABEL = {"R16": "OF", "QF": "CF", "SF": "SF"}


def _to_code(name: str) -> str:
    return TEAM_CODE_MAP.get(name, name)


def _fmt_date(d) -> str | None:
    if d is None or pd.isna(d):
        return None
    d = pd.to_datetime(d)
    return f"{_WEEKDAYS[d.weekday()]} {d.day} {_MONTHS[d.month - 1]}"


def _parse_score(s) -> tuple[int, int, int | None, int | None] | None:
    """'(3) 1–1 (4)' -> (1,1,3,4); '3–0' -> (3,0,None,None); no jugado -> None."""
    s = str(s)
    if s in ("nan", "<NA>", "None", ""):
        return None
    pens = re.findall(r"\((\d+)\)", s)
    core = re.sub(r"\(\d+\)", "", s)
    goals = re.findall(r"\d+", core)
    if len(goals) < 2:
        return None
    gh, ga = int(goals[0]), int(goals[1])
    ph = pa = None
    if len(pens) >= 2:
        ph, pa = int(pens[0]), int(pens[1])
    return gh, ga, ph, pa


def _team_obj(code: str | None, score=None, pen=None, placeholder_label: str | None = None) -> dict:
    if code is None:
        return {"name": placeholder_label or "Por definir", "flag": None, "code": None,
                "score": None, "penalties": None, "placeholder": True}
    return {"name": countries.name_es(code), "flag": countries.flag(code), "code": code,
            "score": score, "penalties": pen, "placeholder": False}


def _fetch_r32(cfg: Config) -> list[dict]:
    import soccerdata as sd

    reader = sd.FBref(leagues=cfg.data.fbref["leagues"], seasons=cfg.data.fbref["seasons"])
    sched = reader.read_schedule(force_cache=True).reset_index()
    r32 = sched[sched["round"] == "Round of 32"]
    out = []
    for _, m in r32.iterrows():
        hc, ac = _to_code(m["home_team"]), _to_code(m["away_team"])
        parsed = _parse_score(m["score"])
        winner = None
        if parsed:
            gh, ga, ph, pa = parsed
            if ph is not None:
                winner = hc if ph > pa else ac
            elif gh != ga:
                winner = hc if gh > ga else ac
        out.append({"home": hc, "away": ac, "date": m["date"], "parsed": parsed, "winner": winner})
    return out


def build_bracket_stages(cfg: Config, bracket: Bracket) -> dict:
    r32 = _fetch_r32(cfg)
    winners_fixed = fixed_winners(bracket)

    # id global de cada partido del bracket.yaml (R32 va aparte, arriba)
    def gid_of(bid: str) -> int:
        rnd, num = bid.split("-") if "-" in bid else (bid, "1")
        base = {"R16": 16, "QF": 24, "SF": 28, "F": 30}[rnd]
        return base + int(num)

    # mapa de conectividad DERIVADO de bracket.yaml (no hardcodeado): a qué
    # partido alimenta cada uno. Así la corrección de semis (QF-1,QF-3 -> SF-1)
    # se respeta sola sin tocar este archivo.
    feeds = {}
    for mm in bracket.matches.values():
        if mm.home_from:
            feeds[mm.home_from] = mm.id
        if mm.away_from:
            feeds[mm.away_from] = mm.id

    def next_gid(bid: str):
        nxt = feeds.get(bid)
        return gid_of(nxt) if nxt else None

    # --- Dieciseisavos (R32), ordenados para alinearse con el octavo que alimentan ---
    r32_by_winner = {m["winner"]: m for m in r32 if m["winner"]}
    dieci_matches = []
    r32_next = {}  # winner_code -> id del dieciseisavo (para nextMatch)
    gid = 1
    for k in range(1, 9):
        r16 = bracket.matches[f"R16-{k}"]
        for slot_team in (r16.home, r16.away):
            src = r32_by_winner.get(slot_team)
            if src is None:
                continue
            gh, ga, ph, pa = src["parsed"]
            hc, ac = src["home"], src["away"]
            winner_idx = 1 if src["winner"] == hc else 2
            dieci_matches.append({
                "id": gid, "date": _fmt_date(src["date"]), "type": _TYPE["R32"],
                "team1": _team_obj(hc, gh, ph), "team2": _team_obj(ac, ga, pa),
                "winner": winner_idx, "nextMatch": 16 + k,
            })
            r32_next[slot_team] = gid
            gid += 1

    # --- Octavos (R16) desde bracket.yaml ---
    octavos = []
    for k in range(1, 9):
        m = bracket.matches[f"R16-{k}"]
        t1 = _team_obj(m.home, m.home_goals if m.played else None)
        t2 = _team_obj(m.away, m.away_goals if m.played else None)
        winner_idx = None
        if m.played and m.winner:
            winner_idx = 1 if m.winner == m.home else 2
        octavos.append({
            "id": 16 + k, "date": _fmt_date(m.date), "type": _TYPE["R16"],
            "team1": t1, "team2": t2, "winner": winner_idx,
            "nextMatch": next_gid(f"R16-{k}"),
        })

    # --- Cuartos / Semis / Final: se resuelven por ganadores; slots indefinidos -> "Ganador X" ---
    def resolve_slot(from_id: str) -> dict:
        code = winners_fixed.get(from_id)
        if code:
            return _team_obj(code)
        rnd = bracket.matches[from_id].round
        idx = int(from_id.split("-")[1])
        return _team_obj(None, placeholder_label=f"Ganador {_FEED_LABEL[rnd]}{idx}")

    def build_ko(round_name: str, ids: list[str]) -> list[dict]:
        out = []
        for mid in ids:
            m = bracket.matches[mid]
            t1 = resolve_slot(m.home_from)
            t2 = resolve_slot(m.away_from)
            winner_idx = None
            if m.played and m.winner:
                # partido ya jugado: mostrar marcador y resaltar al ganador
                t1["score"] = m.home_goals
                t2["score"] = m.away_goals
                winner_idx = 1 if t1["code"] == m.winner else (2 if t2["code"] == m.winner else None)
            out.append({
                "id": gid_of(mid), "date": _fmt_date(m.date), "type": _TYPE[round_name],
                "team1": t1, "team2": t2, "winner": winner_idx,
                "nextMatch": next_gid(mid),
            })
        return out

    cuartos = build_ko("QF", ["QF-1", "QF-2", "QF-3", "QF-4"])
    semis = build_ko("SF", ["SF-1", "SF-2"])
    final = build_ko("F", ["F"])

    # --- Partido por el 3er puesto: perdedores de las semis (bloque aparte) ---
    tp = bracket.third_place
    if tp:
        def loser_of(sf_id: str) -> str | None:
            m = bracket.matches.get(sf_id)
            if m is None:
                return None
            try:
                h, a = bracket.resolve_participants(sf_id, winners_fixed)
            except KeyError:
                return None
            if m.played and m.winner:
                return a if m.winner == h else h
            return None

        sf1, sf2 = tp.get("loser_of", ["SF-1", "SF-2"])
        l1, l2 = loser_of(sf1), loser_of(sf2)
        hg, ag = tp.get("home_goals"), tp.get("away_goals")
        played = bool(tp.get("played"))
        winner_idx = 1 if (played and hg is not None and ag is not None and hg > ag) else \
                     (2 if (played and hg is not None and ag is not None and ag > hg) else None)
        final.append({
            "id": 99, "date": _fmt_date(tp.get("date")), "type": "3er puesto",
            "team1": _team_obj(l1, hg if played else None, placeholder_label="Perdedor SF1"),
            "team2": _team_obj(l2, ag if played else None, placeholder_label="Perdedor SF2"),
            "winner": winner_idx, "nextMatch": None,
        })

    return {"stages": [
        {"name": "Dieciseisavos de final", "matches": dieci_matches},
        {"name": "Octavos de final", "matches": octavos},
        {"name": "Cuartos de final", "matches": cuartos},
        {"name": "Semifinales", "matches": semis},
        {"name": "Final", "matches": final},
    ]}
