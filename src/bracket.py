"""Parseo de data/bracket.yaml: estado del cuadro (partidos jugados + fixture
restante) y su conectividad hasta la final."""
from __future__ import annotations

from dataclasses import dataclass, field

import yaml

from src.config import Config, resolve_path


@dataclass
class BracketMatch:
    id: str
    round: str
    home: str | None = None
    away: str | None = None
    home_from: str | None = None  # id de otro partido: toma al ganador
    away_from: str | None = None
    neutral: bool = True
    venue: str | None = None
    date: str | None = None
    played: bool = False
    home_goals: int | None = None
    away_goals: int | None = None
    decided_by: str | None = None
    winner: str | None = None


@dataclass
class Bracket:
    as_of_date: str
    rounds_order: list[str]
    matches: dict[str, BracketMatch] = field(default_factory=dict)
    # Partido por el 3er puesto: bloque aparte (lo juegan los PERDEDORES de las
    # semis, no un ganador), para no meterlo en `matches` y no afectar el orden
    # de rondas ni la simulación Monte Carlo. Solo se usa para mostrarlo.
    third_place: dict | None = None

    def ordered_ids(self) -> list[str]:
        return sorted(self.matches, key=lambda i: self.rounds_order.index(self.matches[i].round))

    def resolve_participants(self, match_id: str, winners: dict[str, str]) -> tuple[str, str]:
        """Dado un dict {match_id: ganador} ya resuelto para las rondas
        anteriores, devuelve (home, away) del partido `match_id`."""
        m = self.matches[match_id]
        home = m.home if m.home else winners[m.home_from]
        away = m.away if m.away else winners[m.away_from]
        return home, away


def load_bracket(cfg: Config) -> Bracket:
    path = resolve_path(cfg.simulation.bracket_file)
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    matches = {}
    for m in raw["matches"]:
        matches[m["id"]] = BracketMatch(**m)

    return Bracket(as_of_date=raw["as_of_date"], rounds_order=raw["rounds_order"],
                   matches=matches, third_place=raw.get("third_place"))


def fixed_winners(bracket: Bracket) -> dict[str, str]:
    """Partidos ya jugados (played=true): devuelve {match_id: ganador}."""
    return {mid: m.winner for mid, m in bracket.matches.items() if m.played and m.winner}
