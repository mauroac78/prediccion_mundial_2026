"""
Genera data/manual_matches.csv: un dataset SINTETICO de demostracion.

Este NO son resultados reales. Se genera con un modelo Poisson simple sobre
"fuerzas" ficticias por selección para poder correr el pipeline end-to-end
(fetch -> features -> ajuste MLE -> evaluacion -> simulacion) sin depender de
la red. Reemplazar por un export real de `soccerdata` (FBref/Understat) o por
tus propios registros antes de confiar en las predicciones.

Uso: python scripts/make_demo_dataset.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 42

# Selecciones vivas en el Mundial 2026 (a partir de octavos, ver data/bracket.yaml)
ALIVE = ["PAR", "FRA", "CAN", "MAR", "BRA", "NOR", "MEX", "ENG",
         "POR", "ESP", "USA", "BEL", "ARG", "EGY", "SUI", "COL"]
# Selecciones adicionales para dar contexto historico (rivales de amistosos/eliminatorias)
OTHERS = ["GER", "NED", "ITA", "URU", "CHI", "JPN", "KOR", "SEN",
          "GHA", "TUN", "DEN", "CRO", "AUT", "ALG", "AUS", "ECU"]
TEAMS = ALIVE + OTHERS

# Fuerza ficticia (no son ratings reales) solo para que el generador produzca
# marcadores plausibles e internamente consistentes.
rng = np.random.default_rng(SEED)
STRENGTH = {
    "FRA": 92, "BRA": 90, "ARG": 91, "ESP": 88, "ENG": 87, "POR": 85,
    "GER": 84, "NED": 83, "BEL": 82, "ITA": 81, "CRO": 80, "URU": 79,
    "COL": 76, "MAR": 78, "DEN": 75, "USA": 74, "MEX": 73, "SUI": 72,
    "JPN": 71, "SEN": 70, "EGY": 68, "CHI": 67, "AUT": 66, "KOR": 65,
    "GHA": 62, "TUN": 60, "ALG": 59, "AUS": 58, "ECU": 63, "NOR": 69,
    "PAR": 61, "CAN": 64,
}

HOME_ADV_LOG = 0.28  # ventaja de localia generica cuando el partido no es neutral
N_MATCHES = 260
START_DATE = pd.Timestamp("2024-07-01")
END_DATE = pd.Timestamp("2026-06-20")


def simulate_one(date, home, away, neutral):
    diff = (STRENGTH[home] - STRENGTH[away]) / 300.0
    ha = 0.0 if neutral else HOME_ADV_LOG
    mu_home = np.exp(0.30 + diff + ha)
    mu_away = np.exp(0.05 - diff)
    gh = rng.poisson(mu_home)
    ga = rng.poisson(mu_away)
    xg_h = max(0.0, gh + rng.normal(0, 0.45))
    xg_a = max(0.0, ga + rng.normal(0, 0.45))
    return gh, ga, round(xg_h, 2), round(xg_a, 2)


def main():
    days_span = (END_DATE - START_DATE).days
    rows = []
    for _ in range(N_MATCHES):
        home, away = rng.choice(TEAMS, size=2, replace=False)
        date = START_DATE + pd.Timedelta(days=int(rng.integers(0, days_span)))
        neutral = bool(rng.random() < 0.35)
        gh, ga, xgh, xga = simulate_one(date, home, away, neutral)
        rows.append({
            "date": date.strftime("%Y-%m-%d"),
            "home": home,
            "away": away,
            "home_goals": gh,
            "away_goals": ga,
            "home_xg": xgh,
            "away_xg": xga,
            "neutral": neutral,
        })

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)

    header = (
        "# DATOS DE DEMOSTRACION / SINTETICOS. NO son resultados reales.\n"
        "# Generado por scripts/make_demo_dataset.py con un modelo Poisson de\n"
        "# juguete sobre fuerzas ficticias, unicamente para poder correr el\n"
        "# pipeline end-to-end sin red. Reemplazar por datos reales antes de\n"
        "# usar las predicciones en serio. Ver README.md seccion 'Datos'.\n"
    )
    out_path = "data/manual_matches.csv"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(header)
        df.to_csv(f, index=False)
    print(f"Escrito {out_path} con {len(df)} partidos sinteticos.")


if __name__ == "__main__":
    main()
