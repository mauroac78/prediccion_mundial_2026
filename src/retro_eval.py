"""
Evaluación retrospectiva del modelo sobre TODO el Mundial 2026 (cierre).

Para cada partido del torneo, reajusta el Dixon-Coles con SOLO los partidos
anteriores (walk-forward, sin ver el futuro) y lo compara con el resultado real:
RPS y log-loss por partido, curva de calibración (fiabilidad multiclase), y los
partidos donde más acertó y más erró. Todo se embebe en el dashboard (solapa
"Evaluación").

Reutiliza el frame de entrenamiento y los hiperparámetros ya elegidos por CV
(no vuelve a tunear), así que solo agrega los ajustes walk-forward (uno por
fecha del torneo).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import countries
from src.config import Config
from src.dixon_coles import fit as fit_dixon_coles, outcome_probs
from src.evaluate import match_metrics_1x2, match_metrics_scoreline, rps, _true_outcome_idx


def _calibration_bins(pairs: list[tuple[float, int]], n_bins: int = 10) -> list[dict]:
    """Fiabilidad multiclase: junta (prob predicha de un resultado, ocurrió 0/1)
    de los tres resultados de cada partido, y por bin de probabilidad devuelve la
    frecuencia observada. Curva ideal = diagonal."""
    if not pairs:
        return []
    p = np.array([x[0] for x in pairs])
    o = np.array([x[1] for x in pairs])
    edges = np.linspace(0, 1, n_bins + 1)
    out = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        sel = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if sel.sum() == 0:
            continue
        out.append({"lo": int(round(lo * 100)), "hi": int(round(hi * 100)),
                    "pred": round(float(p[sel].mean()), 3),
                    "obs": round(float(o[sel].mean()), 3),
                    "n": int(sel.sum())})
    return out


def compute_evaluation(cfg: Config, df: pd.DataFrame, xi: float, rho: float,
                       lam: float, meta_df: pd.DataFrame) -> dict | None:
    """Walk-forward sobre los partidos de wc_match_meta. Devuelve el payload de
    la solapa de evaluación (o None si no hay datos)."""
    if meta_df.empty:
        return None
    meta = meta_df.copy()
    meta["date"] = pd.to_datetime(meta["date"])
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["pair"] = [tuple(sorted((h, a))) for h, a in zip(df["home"], df["away"])]

    records, cal_pairs = [], []
    for date, day in meta.sort_values("date").groupby("date"):
        pairs_today = {tuple(sorted((r.home, r.away))) for r in day.itertuples()}
        train = df[df["date"] < date]
        # anti-fuga: sacar los partidos de hoy que hayan entrado por desfase de
        # fecha entre fuentes (Sofascore vs FBref pueden diferir 1 día).
        leak = train["pair"].isin(pairs_today) & ((date - train["date"]).dt.days <= 2)
        train = train[~leak]
        if len(train) < 30:
            continue
        model = fit_dixon_coles(train, cfg, xi=xi, rho=rho, lam_reg=lam, as_of=date)
        for r in day.itertuples():
            mat = model.score_matrix(r.home, r.away, True)  # cancha neutral
            p_h, p_d, p_a = outcome_probs(mat)
            hg, ag = int(r.home_goals), int(r.away_goals)
            m = match_metrics_1x2(p_h, p_d, p_a, hg, ag)
            ms = match_metrics_scoreline(mat, hg, ag)
            n = mat.shape[0]
            eg_h = float(sum(i * mat[i, :].sum() for i in range(n)))
            eg_a = float(sum(j * mat[:, j].sum() for j in range(n)))
            records.append({
                "date": date.strftime("%Y-%m-%d"), "round": r.round,
                "home": r.home, "away": r.away, "hg": hg, "ag": ag,
                "p_home": p_h, "p_draw": p_d, "p_away": p_a,
                "eg_home": eg_h, "eg_away": eg_a,
                "rps": m["rps_1x2"], "logloss_score": ms["logloss_score"],
            })
            oi = _true_outcome_idx(hg, ag)
            cal_pairs += [(p_a, int(oi == 0)), (p_d, int(oi == 1)), (p_h, int(oi == 2))]

    if not records:
        return None
    det = pd.DataFrame(records)
    uniform = float(np.mean([rps(np.array([1/3, 1/3, 1/3]), _true_outcome_idx(r.hg, r.ag))
                             for r in det.itertuples()]))

    def _mk(row) -> dict:
        # etiqueta del resultado real y del favorito del modelo
        probs = {"1": row["p_home"], "X": row["p_draw"], "2": row["p_away"]}
        pick = max(probs, key=probs.get)
        real = "1" if row["hg"] > row["ag"] else ("X" if row["hg"] == row["ag"] else "2")
        return {
            "home": row["home"], "away": row["away"],
            "home_flag": countries.flag(row["home"]), "away_flag": countries.flag(row["away"]),
            "date": row["date"], "round": row["round"], "score": f'{row["hg"]}-{row["ag"]}',
            "p_home": round(row["p_home"], 3), "p_draw": round(row["p_draw"], 3),
            "p_away": round(row["p_away"], 3), "pick": pick, "real": real,
            "rps": round(row["rps"], 3),
        }

    best = [_mk(r) for _, r in det.nsmallest(6, "rps").iterrows()]
    worst = [_mk(r) for _, r in det.nlargest(6, "rps").iterrows()]

    # predicción del modelo para la FINAL (para la conclusión "por qué ganó España")
    fin = det[(det["home"] == "ESP") & (det["away"] == "ARG")]
    final_pred = None
    if not fin.empty:
        f = fin.iloc[0]
        final_pred = {"p_esp": round(float(f["p_home"]), 3), "p_draw": round(float(f["p_draw"]), 3),
                      "p_arg": round(float(f["p_away"]), 3),
                      "eg_esp": round(float(f["eg_home"]), 2), "eg_arg": round(float(f["eg_away"]), 2)}

    return {
        "n": len(det),
        "mean_rps": round(float(det["rps"].mean()), 4),
        "uniform_rps": round(uniform, 4),
        "mean_logloss_score": round(float(det["logloss_score"].mean()), 3),
        "calibration": _calibration_bins(cal_pairs),
        "best": best, "worst": worst,
        "final_pred": final_pred,
    }
