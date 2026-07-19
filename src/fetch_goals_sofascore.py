"""
Descarga el DETALLE de cada gol del Mundial 2026 desde Sofascore, para la solapa
"Goles" del dashboard.

Por cada partido finalizado combina dos endpoints:
  - event/{id}/shotmap    -> coordenada del remate (playerCoordinates x,y),
                             coordenada en el arco (goalMouthCoordinates),
                             pie/cabeza (bodyPart), jugada (situation),
                             xG y xGOT (calidad del remate y de la definición),
                             tipo de gol (goalType: regular/penalty/own).
  - event/{id}/incidents  -> asistencia (assist1: quién dio el pase).

OJO: Sofascore NO expone velocidad ni fuerza del disparo (se verificó: no existe
ninguna clave de speed/power en el shotmap). Como métrica de calidad de la
definición se usa xGOT (expected goals on target): cuánto valía el remate según
a qué parte del arco fue -> es lo más cercano a "qué tan buena/potente fue la
definición" que hay disponible.

Coordenadas Sofascore: cancha 0-100 x 0-100. playerCoordinates.x es la distancia
al arco rival (x=0 es la línea de gol), y es el ancho. Se guardan crudas y el
dashboard las dibuja sobre media cancha.

Salida: data/raw/wc_goals.csv (un renglón por gol).

CLI:
  python -m src.fetch_goals_sofascore          # baja y cachea el detalle de goles
"""
from __future__ import annotations

import time

import pandas as pd

from src.config import Config, load_config, resolve_path
from src.fetch_xg_sofascore import _reader, _get_json, _all_events, _SOFA_CODE


def _assists_by_key(reader, event_id: int) -> dict:
    """{(scorer_name, minute): {assist, ax_raw, ay_raw}} desde incidents.

    El nombre del asistidor sale de assist1. La COORDENADA del asistidor sale de
    footballPassingNetworkAction: la acción marcada `isAssist: True` es el pase
    del gol. Se devuelve CRUDA (sin transformar): la orientación del
    passing-network depende de local/visitante, así que la conversión al sistema
    del shotmap (arco en x=0) se hace en _goal_rows, que conoce is_home."""
    try:
        inc = _get_json(reader, f"event/{event_id}/incidents")
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    for i in inc.get("incidents", []):
        if i.get("incidentType") != "goal":
            continue
        scorer = i.get("player", {}).get("name")
        minute = i.get("time")
        assist = i.get("assist1", {}).get("name") if i.get("assist1") else None
        ax_raw = ay_raw = None
        for a in i.get("footballPassingNetworkAction", []) or []:
            if a.get("isAssist") is True:
                pc = a.get("playerCoordinates") or {}
                if pc.get("x") is not None and pc.get("y") is not None:
                    ax_raw, ay_raw = float(pc["x"]), float(pc["y"])
                break
        if scorer is not None:
            out[(scorer, minute)] = {"assist": assist, "ax_raw": ax_raw, "ay_raw": ay_raw}
    return out


def _goal_rows(reader, event) -> list[dict]:
    eid = event["id"]
    hn, an = event["homeTeam"]["name"], event["awayTeam"]["name"]
    hc, ac = _SOFA_CODE.get(hn), _SOFA_CODE.get(an)
    ts = event.get("startTimestamp")
    date = pd.to_datetime(ts, unit="s").strftime("%Y-%m-%d") if ts else None

    try:
        shot = _get_json(reader, f"event/{eid}/shotmap")
    except Exception:  # noqa: BLE001
        return []
    goals = [s for s in shot.get("shotmap", []) if s.get("shotType") == "goal"]
    if not goals:
        return []
    # Sofascore a veces duplica el shotmap (el mismo gol aparece dos veces con id
    # distinto y minuto igual o ±1, p.ej. AUT-JOR: 8 goles crudos para un 3-1). Se
    # dedup por (jugador, tipo) colapsando remates a <=1' de distancia. Umbral 1'
    # (no 2') para NO borrar dobletes reales rápidos: p.ej. Bellingham a 36' y 38'
    # en MEX-ING son dos goles legítimos.
    goals.sort(key=lambda s: s.get("time") or 0)
    last_min: dict[tuple, int] = {}
    uniq = []
    for s in goals:
        key = (s.get("player", {}).get("id"), s.get("goalType"))
        t = s.get("time") or 0
        if key in last_min and t - last_min[key] <= 1:
            continue
        last_min[key] = t
        uniq.append(s)
    goals = uniq
    assists = _assists_by_key(reader, eid)

    rows = []
    for g in goals:
        # Sofascore marca isHome = equipo que SE BENEFICIA del gol, también en los
        # goles en contra (ahí el 'player' es el rival que la metió en su propia
        # valla, pero isHome ya apunta al que suma el gol). Por eso el gol cuenta
        # SIEMPRE para el lado de isHome, sin invertir por goal_type.
        is_home = bool(g.get("isHome"))
        goal_type = g.get("goalType", "regular")
        scoring_team = hc if is_home else ac
        pc = g.get("playerCoordinates", {}) or {}
        gm = g.get("goalMouthCoordinates", {}) or {}
        scorer = g.get("player", {}).get("name")
        minute = g.get("time")
        ainfo = assists.get((scorer, minute), {})
        # Convertir la coord del asistidor al sistema del shotmap (arco en x=0).
        # El passing-network orienta según lado: el LOCAL ataca hacia x=100 (hay
        # que espejar 100-x, 100-y), el VISITANTE hacia x=0 (ya coincide). Se usa
        # el is_home del REMATE (el asistidor es del mismo equipo que el goleador).
        ax = ay = None
        if ainfo.get("ax_raw") is not None:
            if is_home:
                ax, ay = round(100 - ainfo["ax_raw"], 1), round(100 - ainfo["ay_raw"], 1)
            else:
                ax, ay = round(ainfo["ax_raw"], 1), round(ainfo["ay_raw"], 1)
        rows.append({
            "date": date, "home": hc, "away": ac,
            "team": scoring_team, "is_home": is_home,
            "scorer": scorer, "assist": ainfo.get("assist"),
            "minute": minute, "body_part": g.get("bodyPart"),
            "situation": g.get("situation"), "goal_type": goal_type,
            "xg": round(float(g["xg"]), 3) if g.get("xg") is not None else None,
            "xgot": round(float(g["xgot"]), 3) if g.get("xgot") is not None else None,
            "shot_x": pc.get("x"), "shot_y": pc.get("y"),
            "assist_x": ax, "assist_y": ay,
            "gm_y": gm.get("y"), "gm_z": gm.get("z"),
            "gm_location": g.get("goalMouthLocation"),
        })
    return rows


def fetch(cfg: Config) -> pd.DataFrame:
    reader = _reader()
    print("[goals] bajando lista de partidos del Mundial 2026 (Sofascore)...")
    events = _all_events(reader)
    finished = [e for e in events if e.get("status", {}).get("type") == "finished"]
    print(f"[goals] {len(finished)} partidos finalizados; bajando shotmap+incidents...")

    all_rows = []
    for i, e in enumerate(finished, 1):
        all_rows.extend(_goal_rows(reader, e))
        if i % 15 == 0:
            print(f"[goals]   {i}/{len(finished)}...")
        time.sleep(0.3)

    df = pd.DataFrame(all_rows)
    if not df.empty:
        df = df[df["team"].notna()].sort_values(["date", "minute"]).reset_index(drop=True)
    out = resolve_path(cfg.data.raw_dir) / "wc_goals.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    n_assist = int(df["assist"].notna().sum()) if not df.empty else 0
    print(f"[goals] guardado {out}: {len(df)} goles ({n_assist} con asistencia).")
    return df


def main() -> None:
    cfg = load_config()
    fetch(cfg)


if __name__ == "__main__":
    main()
