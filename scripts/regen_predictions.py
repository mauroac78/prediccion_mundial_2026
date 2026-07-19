"""Regenera los CSV de predicción de los partidos pendientes con el modelo
actual (blend). Ajusta el modelo una sola vez y predice varios cruces.

Uso: PYTHONPATH=. python scripts/regen_predictions.py
"""
from __future__ import annotations

from src.config import load_config
from src.evaluate import select_and_evaluate
from src.predict import predict_match, print_prediction, export_prediction_csv

# Próximos partidos: la FINAL y el partido por el tercer puesto.
MATCHES = [("ESP", "ARG"), ("FRA", "ENG")]


def main():
    cfg = load_config()
    print(f"Ajustando el mejor modelo (signal.mode={cfg.signal.mode})...")
    rep = select_and_evaluate(cfg)
    model = rep["model"]
    print(f"xi={rep['xi']}, rho={rep['rho']}  |  RPS backtest del elegido: "
          f"{rep['backtest_summary'].iloc[0]['rps_1x2']:.4f}\n")
    for home, away in MATCHES:
        pred = predict_match(cfg, home, away, model, knockout=True)
        print_prediction(pred)
        export_prediction_csv(pred, cfg)
        print()


if __name__ == "__main__":
    main()
