"""
Cliente WhoScored con fix para el bug de envoltura HTML de soccerdata.

Diagnóstico (2026-07-05): `WhoScored.read_schedule` pide los fixtures a un
endpoint JSON (`/tournaments/{stage}/data/?d=YYYYMM`) con `var=None`, lo que
hace que `soccerdata` guarde el `page_source` del navegador. Chrome envuelve
el JSON crudo en `<html><head></head><body>{...}</body></html>` y el
`json.load()` posterior explota en el primer carácter. NO es un bloqueo
anti-bot: el JSON completo está adentro del HTML (verificado contra la caché
real en ~/soccerdata/data/WhoScored/matches/). El calendario no sufre el bug
porque se pide con `var="wsCalendar"` (execute_script devuelve el objeto
limpio).

Fix: subclase que desenvuelve el JSON en `_validate_page` solo para los
endpoints `/data/`. El resto de las páginas (previews de partidos, que son
HTML de verdad y se parsean con lxml) pasan intactas.
"""
from __future__ import annotations

import json

import soccerdata as sd

from src.fetch_data import TEAM_CODE_MAP


class WhoScoredFixed(sd.WhoScored):
    """sd.WhoScored con el JSON de fixtures desenvuelto del page_source."""

    # soccerdata resuelve las ligas soportadas mirando cls.__name__ contra su
    # LEAGUE_DICT interno; una subclase con otro nombre quedaría sin ligas
    # válidas. Se hereda explícitamente el mapeo de la clase original.
    _all_leagues_dict = sd.WhoScored._all_leagues()

    def _validate_page(self, url: str) -> str:
        page = super()._validate_page(url)  # mantiene el chequeo de bloqueo Incapsula
        if "/data/" not in url:
            return page
        start, end = page.find("{"), page.rfind("}")
        if start == -1 or end <= start:
            raise ValueError(f"El endpoint JSON {url} no devolvió un objeto JSON reconocible.")
        candidate = page[start:end + 1]
        json.loads(candidate)  # si no parsea, levanta -> dispara el retry de soccerdata
        return candidate


def fetch_missing_players(cfg, match_ids: list[int] | None = None):
    """Lista oficial de lesionados/suspendidos por partido según WhoScored.

    Devuelve un DataFrame con columnas [team (código 3 letras), player,
    reason, status, game] para los partidos pedidos (o todos los del
    calendario si match_ids es None).
    """
    reader = WhoScoredFixed(leagues=["INT-World Cup"], seasons=[2026])
    df = reader.read_missing_players(match_id=match_ids).reset_index()
    if df.empty:
        return df
    df["team"] = df["team"].map(lambda t: TEAM_CODE_MAP.get(t, t))
    return df[["game", "game_id", "team", "player", "reason", "status"]]
