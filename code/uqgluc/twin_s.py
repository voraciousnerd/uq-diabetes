"""E18 arms S and B of the current twin (decision D65). Same equations, filter and identification procedure as twin.py (v3); only:
  S  (stability repair): after every measurement update the glucose state is projected into [G_LO, G_HI] and the CGM-bias state into
     [-B_MAX, B_MAX]. Motivation: E13b (runs/E13b_divergence/FINDINGS.md): glucose and bias are only observed through their sum, and
     unbounded they drift apart (G > 800, b < -600) until the forecast step, which clips G but not b, returns impossible values.
     B_MAX = 40 mg/dL is OUR choice, written in runs/E18_richer_twins/DEFINITION.md before any S result was seen
     (CGM error is of the order of 10-15 % of the reading, so a standing offset above 40 mg/dL is not credible as sensor bias).
  B  (physiological resting glucose, on top of S): Gb ~ N(119.13, 7.11) mg/dL restricted to [70, 180] instead of the data-derived prior
     (median 202). Values from ReplayBG's definePriorPDF.m (Cappon et al., IEEE TBME 2023). As D38, the prior enters with exact
     Bayesian weight (divided by the number of observations); the support limits enter as a barrier.
The projection ignores the covariance (an approximation, stated as such)."""
from __future__ import annotations
import numpy as np
from numba import njit
from . import twin as T

B_MAX = 40.0
G_LO, G_HI = 20.0, 600.0
GB_MEAN, GB_SD, GB_LO_B, GB_HI_B = 119.13, 7.11, 70.0, 180.0


@njit(cache=True)
def run_filter_s(kind, z, ui, uc, basal_dev, th, Q, R, x0, P0, origins, Hmax, store_innov, oracle, bmax):
    """twin.run_filter with the projection of the glucose and bias states after each measurement update."""
    N = z.shape[0]
    x = x0.copy(); P = P0.copy()
    h = np.zeros(T.NX); h[0] = 1.0; h[6] = 1.0
    I = np.eye(T.NX)
    mu = np.full((origins.shape[0], Hmax), np.nan); var = np.full((origins.shape[0], Hmax), np.nan)
    innov = np.full(N, np.nan)
    nll = 0.0; nobs = 0; k = 0
    for t in range(N):
        if t > 0:
            x, P = T._predict(kind, x, P, ui[t - 1], uc[t - 1], th, Q)
        if not np.isnan(z[t]):
            Ph = P @ h
            S = h @ Ph + R
            y = z[t] - (x[0] + x[6])
            K = Ph / S
            x = x + K * y
            A = I - np.outer(K, h)
            P = A @ P @ A.T + R * np.outer(K, K)
            P = 0.5 * (P + P.T)
            x[0] = min(max(x[0], G_LO), G_HI)
            x[6] = min(max(x[6], -bmax), bmax)
            nll += 0.5 * (np.log(2 * np.pi * S) + y * y / S); nobs += 1
            if store_innov:
                innov[t] = y / np.sqrt(S)
        while k < origins.shape[0] and origins[k] == t:
            xf = x.copy(); Pf = P.copy()
            for hh in range(Hmax):
                if oracle and t + hh < N:
                    uih, uch = ui[t + hh], uc[t + hh]
                else:
                    uih, uch = basal_dev[t], 0.0
                xf, Pf = T._predict(kind, xf, Pf, uih, uch, th, Q)
                mu[k, hh] = xf[0] + xf[6]
                var[k, hh] = Pf[0, 0] + 2 * Pf[0, 6] + Pf[6, 6] + R
            k += 1
    return nll / max(nobs, 1), mu, var, innov


def penalty_b(v, n_obs, v0):
    """Arm B: priors on log p1, log p3, log c as v3 (D38); Gb ~ N(119.13, 7.11) with exact Bayesian weight; support [70, 180]; trust region (D39)."""
    v = np.asarray(v, float)
    n = max(n_obs, 1)
    lp = 0.5 * np.sum(((v[:3] - T.PRIOR_MEAN[:3]) / T.PRIOR_SD[:3]) ** 2) / n
    gb = T._gb(v[3])
    lp += 0.5 * ((gb - GB_MEAN) / GB_SD) ** 2 / n
    out = max(GB_LO_B - gb, 0.0) + max(gb - GB_HI_B, 0.0)
    ex = np.maximum(np.abs(v - v0) - T.TRUST, 0.0)
    return lp + (out / 10.0) ** 2 + np.sum(ex ** 2)


def gb_logit(gb):
    q = (gb - T.GB_LO) / (T.GB_HI - T.GB_LO)
    return float(np.log(q / (1 - q)))


def objective_s(v, z, ui, uc, bd, origins, horizons, arm, v0, w_ms=1.0, bmax=B_MAX):
    """T.objective with run_filter_s (EKF only); arm 'S' uses the v3 prior, arm 'B' the physiological resting-glucose prior."""
    v = np.asarray(v, float)
    n_obs = int(np.sum(~np.isnan(z)))
    pen = T.penalty(v, n_obs, v0) if arm == "S" else penalty_b(v, n_obs, v0)
    th, Q, R = T.unpack(v)
    x0, P0 = T.init_state(z)
    try:
        nll1, mu, var, _ = run_filter_s(0, z, ui, uc, bd, th, Q, R, x0, P0, origins, max(horizons), False, False, bmax)
    except Exception:
        return 1e9
    ms = 0.0
    for h in horizons:
        y = z[origins + h]; m = mu[:, h - 1]; s2 = var[:, h - 1]
        if np.any(s2 <= 0) or not np.all(np.isfinite(m)):
            return 1e9
        ms += np.mean(0.5 * (np.log(2 * np.pi * s2) + (y - m) ** 2 / s2))
    f = nll1 + w_ms * ms / len(horizons) + pen
    return f if np.isfinite(f) else 1e9
