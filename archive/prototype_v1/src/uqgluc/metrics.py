"""Conformal intervals and accuracy / UQ metrics."""
from __future__ import annotations
import numpy as np, pandas as pd
from scipy.stats import norm
from .data import DT, HORIZONS


# =============================================================================
# 5. Conformal + metrics
# =============================================================================
def conformal_interval(y_cal, mu_cal, var_cal, mu, var, alpha=0.05):
    """Split conformal with locally-scaled scores |y-mu|/sd. Works per horizon (columns)."""
    lo = np.zeros_like(mu); hi = np.zeros_like(mu)
    for j in range(mu.shape[1]):
        s = np.abs(y_cal[:, j] - mu_cal[:, j]) / np.sqrt(var_cal[:, j])
        n = len(s)
        q = np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
        sd = np.sqrt(var[:, j])
        lo[:, j], hi[:, j] = mu[:, j] - q * sd, mu[:, j] + q * sd
    return lo, hi


def crps_gauss(y, mu, sd):
    z = (y - mu) / sd
    return sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def calibration_curve(y, mu, var, levels=np.linspace(0.05, 0.95, 19)):
    sd = np.sqrt(var)
    return levels, np.array([np.mean(np.abs(y - mu) <= norm.ppf(0.5 + l / 2) * sd) for l in levels])


def evaluate(y, mu, var=None, lo=None, hi=None, alpha=0.05):
    """All metrics for one horizon (1-D arrays). Pass var for Gaussian metrics or (lo, hi) for intervals."""
    out = dict(RMSE=np.sqrt(np.mean((y - mu) ** 2)), MAE=np.mean(np.abs(y - mu)),
               MARD=100 * np.mean(np.abs(y - mu) / y))
    if var is not None:
        sd = np.sqrt(var)
        z = norm.ppf(1 - alpha / 2)
        lo, hi = mu - z * sd, mu + z * sd
        out["NLL"] = np.mean(0.5 * (np.log(2 * np.pi * var) + (y - mu) ** 2 / var))
        out["CRPS"] = np.mean(crps_gauss(y, mu, sd))
        lv, ob = calibration_curve(y, mu, var)
        out["CalErr"] = np.mean(np.abs(ob - lv))
    if lo is not None:
        out["PICP95"] = np.mean((y >= lo) & (y <= hi))
        out["MPIW95"] = np.mean(hi - lo)
    return out


RANGES = {"all": (0, 1e9), "hypo <70": (0, 70), "euglyc 70-180": (70, 180), "hyper >180": (180, 1e9)}


def metrics_table(preds, horizons=HORIZONS, by_range=False):
    """preds[name] = dict(y, mu, var[, lo, hi]) with arrays (n, n_horizons)."""
    rows = []
    for name, p in preds.items():
        for j, h in enumerate(horizons):
            for rname, (a, b) in (RANGES.items() if by_range else [("all", RANGES["all"])]):
                m = (p["y"][:, j] >= a) & (p["y"][:, j] < b)
                if m.sum() < 20:
                    continue
                r = evaluate(p["y"][m, j], p["mu"][m, j],
                             None if p.get("var") is None else p["var"][m, j],
                             None if p.get("lo") is None else p["lo"][m, j],
                             None if p.get("hi") is None else p["hi"][m, j])
                rows.append(dict(model=name, horizon_min=h * DT, range=rname, n=int(m.sum()), **r))
    return pd.DataFrame(rows)


def acf(x, nlags=24):
    x = x[~np.isnan(x)]; x = x - x.mean()
    d = np.dot(x, x)
    return np.array([np.dot(x[:len(x) - k], x[k:]) / d for k in range(nlags + 1)])

