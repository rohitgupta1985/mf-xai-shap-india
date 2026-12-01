"""Evaluation metrics and forecast-comparison tests shared by all model notebooks."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def metrics(y, p, target):
    y, p = np.asarray(y), np.asarray(p)
    m = {"RMSE": float(np.sqrt(mean_squared_error(y, p))),
         "MAE": float(mean_absolute_error(y, p)),
         "R2": float(r2_score(y, p))}
    if target == "target_ret":
        m["DirAcc"] = float(np.mean(np.sign(p) == np.sign(y)))
    return m


def diebold_mariano(df, pred_a, pred_b, actual="actual", date="nav_date", horizon=20):
    """
    Diebold-Mariano test (squared-error loss) with the Harvey, Leybourne & Newbold (1997)
    small-sample correction.

    Panel data: the loss differential is first averaged across schemes on each date,
    giving one time series. Because the targets look `horizon` days ahead, consecutive
    errors overlap, so the long-run variance uses autocovariances up to lag horizon-1.

    Returns (DM statistic, two-sided p-value). Negative DM => model A has lower loss.
    """
    d = ((df[pred_a] - df[actual]) ** 2 - (df[pred_b] - df[actual]) ** 2)
    d = d.groupby(df[date]).mean().sort_index().values
    T = len(d)
    dbar = d.mean()
    h = horizon
    gamma = [np.mean((d[k:] - dbar) * (d[:T - k] - dbar)) for k in range(h)]
    lrv = gamma[0] + 2 * sum(gamma[1:])
    if lrv <= 0:                       # fall back to plain variance if HAC goes negative
        lrv = gamma[0]
    dm = dbar / np.sqrt(lrv / T)
    hln = np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    dm_adj = dm * hln
    p = 2 * stats.t.sf(abs(dm_adj), df=T - 1)
    return float(dm_adj), float(p)
