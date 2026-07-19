"""
Evaluación y selección de modelo por RPS fuera de muestra:
- RPS y log-loss del 1X2 (orden natural away < draw < home).
- Log-loss (y Brier multiclase) del marcador exacto.
- Tuning de xi/rho por validación cruzada temporal (walk-forward, expanding
  window), no a mano.
- Tabla comparativa Dixon-Coles-con-decaimiento vs Poisson simple vs Elo.
- Curva de calibración.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import Config
from src.dixon_coles import outcome_probs
from src.dixon_coles import fit as fit_dixon_coles
from src.baselines import fit_elo, fit_poisson_simple

OUTCOME_ORDER = ("away", "draw", "home")  # orden natural para RPS: away < draw < home


def rps(probs_away_draw_home: np.ndarray, true_idx: int) -> float:
    r = len(probs_away_draw_home)
    cum_p = np.cumsum(probs_away_draw_home)
    cum_o = np.cumsum(np.eye(r)[true_idx])
    return float(np.sum((cum_p - cum_o) ** 2) / (r - 1))


def logloss(probs_away_draw_home: np.ndarray, true_idx: int) -> float:
    return float(-np.log(max(probs_away_draw_home[true_idx], 1e-12)))


def _true_outcome_idx(home_goals: float, away_goals: float) -> int:
    if home_goals > away_goals:
        return 2  # home
    if home_goals == away_goals:
        return 1  # draw
    return 0  # away


def match_metrics_1x2(p_home: float, p_draw: float, p_away: float,
                       home_goals: float, away_goals: float) -> dict:
    probs = np.array([p_away, p_draw, p_home])  # away, draw, home
    true_idx = _true_outcome_idx(home_goals, away_goals)
    return {"rps_1x2": rps(probs, true_idx), "logloss_1x2": logloss(probs, true_idx)}


def match_metrics_scoreline(mat: np.ndarray, home_goals: int, away_goals: int) -> dict:
    max_g = mat.shape[0] - 1
    hg = min(int(home_goals), max_g)
    ag = min(int(away_goals), max_g)
    p_true = max(mat[hg, ag], 1e-12)
    flat = mat.ravel()
    true_idx = hg * mat.shape[1] + ag
    brier = float(np.sum(flat ** 2) - 2 * flat[true_idx] + 1)  # sum((p_k - o_k)^2)
    return {"logloss_score": float(-np.log(p_true)), "brier_score": brier}


def time_fold_splits(dates: pd.Series, n_folds: int, test_frac: float = 0.4) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Ventanas expansivas: reserva el test_frac más reciente para test, partido
    en n_folds tramos consecutivos. Entrenamiento = todo lo anterior al tramo."""
    uniq = np.sort(dates.unique())
    n = len(uniq)
    test_start_idx = int(n * (1 - test_frac))
    test_dates = uniq[test_start_idx:]
    if len(test_dates) < n_folds:
        n_folds = max(1, len(test_dates))
    chunks = np.array_split(test_dates, n_folds)
    return [(pd.Timestamp(c[0]), pd.Timestamp(c[-1])) for c in chunks if len(c) > 0]


def _fold_rps_for_dc(train: pd.DataFrame, test: pd.DataFrame, cfg: Config,
                      xi: float, rho: float, lam: float, as_of: pd.Timestamp) -> float:
    model = fit_dixon_coles(train, cfg, xi=xi, rho=rho, lam_reg=lam, as_of=as_of)
    vals = []
    for _, row in test.iterrows():
        mat = model.score_matrix(row["home"], row["away"], bool(row["neutral"]))
        p_home, p_draw, p_away = outcome_probs(mat)
        m = match_metrics_1x2(p_home, p_draw, p_away, row["home_goals"], row["away_goals"])
        vals.append(m["rps_1x2"])
    return float(np.mean(vals)) if vals else np.nan


def tune_hyperparams(df: pd.DataFrame, cfg: Config) -> tuple[float, float, float, pd.DataFrame]:
    """Grid search de (xi, rho, lambda_reg) minimizando el RPS 1X2 fuera de
    muestra, con validación temporal walk-forward (ventanas expansivas)."""
    tune_cfg = cfg.model.tune
    if not tune_cfg.get("enabled", True):
        return cfg.model.xi_decay, cfg.model.rho, cfg.model.get("lambda_reg", 0.0), pd.DataFrame()

    lambda_grid = tune_cfg.get("lambda_grid", [0.0])
    folds = time_fold_splits(df["date"], tune_cfg["n_time_folds"])
    rows = []
    for xi in tune_cfg["xi_grid"]:
        for rho in tune_cfg["rho_grid"]:
            for lam in lambda_grid:
                fold_scores = []
                for start, end in folds:
                    train = df[df["date"] < start]
                    test = df[(df["date"] >= start) & (df["date"] <= end)]
                    if len(train) < 20 or test.empty:
                        continue
                    fold_scores.append(_fold_rps_for_dc(train, test, cfg, xi, rho, lam, as_of=start))
                if fold_scores:
                    rows.append({"xi": xi, "rho": rho, "lambda_reg": lam,
                                 "rps_cv": float(np.mean(fold_scores)), "n_folds": len(fold_scores)})

    results = pd.DataFrame(rows).sort_values("rps_cv").reset_index(drop=True)
    if results.empty:
        return cfg.model.xi_decay, cfg.model.rho, cfg.model.get("lambda_reg", 0.0), results
    best = results.iloc[0]
    return float(best["xi"]), float(best["rho"]), float(best["lambda_reg"]), results


def backtest_holdout(df: pd.DataFrame, cfg: Config, xi: float, rho: float, lam: float = 0.0,
                      test_frac: float = 0.2) -> dict:
    """Backtest final: entrena con el (1-test_frac) más antiguo, evalúa en el
    resto (los partidos 'ya jugados' más recientes -> stand-in del Mundial
    en curso si el dataset cargado incluye esos partidos)."""
    uniq = np.sort(df["date"].unique())
    split_date = pd.Timestamp(uniq[int(len(uniq) * (1 - test_frac))])
    train = df[df["date"] < split_date]
    test = df[df["date"] >= split_date]
    if train.empty or test.empty:
        raise ValueError("No hay suficientes datos para separar train/test del backtest.")

    dc_model = fit_dixon_coles(train, cfg, xi=xi, rho=rho, lam_reg=lam, as_of=split_date)
    poisson_model = fit_poisson_simple(train, cfg, as_of=split_date)
    elo_model = fit_elo(train, cfg)

    rows = []
    for _, row in test.iterrows():
        home, away, neutral = row["home"], row["away"], bool(row["neutral"])
        hg, ag = row["home_goals"], row["away_goals"]

        home_win = int(hg > ag)

        mat_dc = dc_model.score_matrix(home, away, neutral)
        p_h, p_d, p_a = outcome_probs(mat_dc)
        m_dc = match_metrics_1x2(p_h, p_d, p_a, hg, ag)
        m_dc.update(match_metrics_scoreline(mat_dc, hg, ag))
        m_dc.update({"model": "dixon_coles_decay", "p_home": p_h, "home_win": home_win})
        rows.append(m_dc)

        mat_p = poisson_model.score_matrix(home, away, neutral)
        p_h, p_d, p_a = outcome_probs(mat_p)
        m_p = match_metrics_1x2(p_h, p_d, p_a, hg, ag)
        m_p.update(match_metrics_scoreline(mat_p, hg, ag))
        m_p.update({"model": "poisson_simple", "p_home": p_h, "home_win": home_win})
        rows.append(m_p)

        p_h, p_d, p_a = elo_model.match_probs(home, away, neutral)
        m_e = match_metrics_1x2(p_h, p_d, p_a, hg, ag)
        m_e.update({"model": "elo_pi_ratings", "p_home": p_h, "home_win": home_win})
        rows.append(m_e)

    detail = pd.DataFrame(rows)
    summary = (detail.groupby("model")
               .agg(rps_1x2=("rps_1x2", "mean"), logloss_1x2=("logloss_1x2", "mean"),
                    logloss_score=("logloss_score", "mean"), brier_score=("brier_score", "mean"),
                    n=("rps_1x2", "size"))
               .reset_index()
               .sort_values("rps_1x2"))
    return {"summary": summary, "detail": detail, "n_test": len(test), "split_date": split_date}


def calibration_table(detail: pd.DataFrame, model_name: str, n_bins: int = 10) -> pd.DataFrame:
    """Calibración de P(home) para un modelo: bins de probabilidad predicha vs
    frecuencia empírica observada de victoria local."""
    sub = detail[detail["model"] == model_name].copy()
    if "p_home" not in sub.columns:
        return pd.DataFrame()
    sub["bin"] = pd.cut(sub["p_home"], bins=np.linspace(0, 1, n_bins + 1), include_lowest=True)
    grouped = sub.groupby("bin", observed=True).agg(
        p_mean=("p_home", "mean"), obs_rate=("home_win", "mean"), n=("p_home", "size")
    ).reset_index()
    return grouped


def select_and_evaluate(cfg: Config) -> dict:
    """Orquesta todo el proceso de selección de modelo: carga datos, tunea
    xi/rho por CV temporal, corre el backtest comparativo contra baselines,
    y ajusta el modelo final de producción sobre todos los datos."""
    from src.fetch_data import get_match_history
    from src.features import prepare_training_frame

    raw = get_match_history(cfg)
    df = prepare_training_frame(raw, cfg)

    xi, rho, lam, tuning_table = tune_hyperparams(df, cfg)
    backtest = backtest_holdout(df, cfg, xi, rho, lam)

    as_of = df["date"].max()
    final_model = fit_dixon_coles(df, cfg, xi=xi, rho=rho, lam_reg=lam, as_of=as_of)

    return {
        "model": final_model,
        "xi": xi, "rho": rho, "lambda_reg": lam,
        "tuning_table": tuning_table,
        "backtest_summary": backtest["summary"],
        "backtest_detail": backtest["detail"],
        "n_test": backtest["n_test"],
        "split_date": backtest["split_date"],
        "training_frame": df,
        "as_of": as_of,
    }


def main() -> None:
    from src.config import load_config, resolve_path

    cfg = load_config()
    report = select_and_evaluate(cfg)

    print(f"Datos de entrenamiento: {len(report['training_frame'])} partidos "
          f"(hasta {report['as_of'].date()})")
    print(f"xi elegido por CV: {report['xi']:.5f}   rho: {report['rho']:.3f}   "
          f"lambda_reg (regularización): {report['lambda_reg']:.4f}")
    print(f"Backtest sobre {report['n_test']} partidos posteriores a {report['split_date'].date()}\n")
    print("=== Comparación de modelos (RPS 1X2, menor es mejor) ===")
    print(report["backtest_summary"].to_string(index=False))
    print("(elo_pi_ratings no modela marcador exacto -> logloss_score/brier_score quedan NaN)")

    out_dir = resolve_path(cfg.output.export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg.output.get("csv_export", True):
        report["backtest_summary"].to_csv(out_dir / "backtest_comparison.csv", index=False)
        if not report["tuning_table"].empty:
            report["tuning_table"].to_csv(out_dir / "tuning_grid.csv", index=False)
        print(f"\nExportado: {out_dir / 'backtest_comparison.csv'}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        cal = calibration_table(report["backtest_detail"], "dixon_coles_decay")
        if not cal.empty:
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.plot([0, 1], [0, 1], "--", color="gray", label="calibración perfecta")
            ax.plot(cal["p_mean"], cal["obs_rate"], "o-", label="dixon_coles_decay")
            ax.set_xlabel("Probabilidad predicha P(gana local)")
            ax.set_ylabel("Frecuencia observada")
            ax.set_title("Curva de calibración")
            ax.legend()
            fig.tight_layout()
            fig.savefig(out_dir / "calibration.png", dpi=120)
            print(f"Exportado: {out_dir / 'calibration.png'}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
