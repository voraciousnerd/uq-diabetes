"""Physiological digital twin + Bayesian filters (EKF, UKF), numba-compiled. Decisions D11-D13, D24-D28, D35-D39.

State x = [G, X, I1, I2, Q1, Q2, b]
  G  plasma glucose (mg/dL)              X  remote insulin action (1/min), relative to basal (Bergman 1979)
  I1,I2 sc insulin compartments (U, deviation from reference basal; Hovorka 2004)
  Q1,Q2 gut compartments (g; Hovorka 2004)   b  CGM bias / slow drift (mg/dL)
Dynamics (1-min Euler sub-steps, 5 per CGM step):
  dG = -p1 (G - Gb) - X G + c Q2 / tm      dX = -p2 X + p3 I2
  dI1 = u_ins - I1/ti     dI2 = (I1 - I2)/ti     dQ1 = u_carb - Q1/tm     dQ2 = (Q1 - Q2)/tm
Observation  z = G + b + v,  v ~ N(0, R)
Input convention: u[k] is delivered during grid bin [k, k+1); the transition k -> k+1 uses u[k].
At a forecast origin t the inputs from bin t on are UNKNOWN (D6): future boluses / carbs = 0, future basal = basal rate
in force at t.  oracle=True (E02 ablation only) uses the logged future inputs instead.

Version history
  v1 (E01 first pass, INVALID): unpack() clipped the raw Gb parameter to <= 40 mg/dL and allowed R -> 0; standard
     covariance update -> covariance lost positive-definiteness and the EKF diverged for two subjects.
  v2: Gb mapped smoothly to [40, 400] mg/dL (D37); R >= 1 (mg/dL)^2 (D35); Joseph-form update (D36); `oracle` argument.
     E01-v2 diagnosis: ML estimates collapsed to non-physiological values for several subjects (SI≈0 for 544/570/596,
     c≈0 for 570/584, p1≈0 & Gb=40 for 567; gut noise exploded for 570 -> UKF failure) and raw parameters drifted
     to |v|>>40 where the overflow clip makes the objective flat.
  v3: MAP identification (D38): Gaussian population priors on (log p1, log p3, log c, logit Gb) from the standard
     two-stage method over the E01-v2 fit-split estimates; + trust region |v - theta0| <= 10 on every raw parameter (D39).
"""
from __future__ import annotations
import numpy as np
from numba import njit

NX = 7
R_MIN = 1.0                                       # D35: numerical floor for the CGM noise variance, (mg/dL)^2
GB_LO, GB_HI = 40.0, 400.0                        # D37: CGM reporting range (mg/dL)

# theta layout: p1, p2, p3, ti, tm, c, Gb
@njit(cache=True)
def _substep(x, ui, uc, th):
    p1, p2, p3, ti, tm, c, Gb = th[0], th[1], th[2], th[3], th[4], th[5], th[6]
    G, X, I1, I2, Q1, Q2, b = x[0], x[1], x[2], x[3], x[4], x[5], x[6]
    y = np.empty(NX)
    y[0] = min(max(G + (-p1 * (G - Gb) - X * G + c * Q2 / tm), 20.0), 600.0)
    y[1] = X + (-p2 * X + p3 * I2)
    y[2] = I1 + (ui - I1 / ti)
    y[3] = I2 + (I1 - I2) / ti
    y[4] = max(Q1 + (uc - Q1 / tm), 0.0)
    y[5] = max(Q2 + (Q1 - Q2) / tm, 0.0)
    y[6] = b
    return y


@njit(cache=True)
def _jac(x, th):
    p1, p2, p3, ti, tm, c = th[0], th[1], th[2], th[3], th[4], th[5]
    M = np.eye(NX)
    M[0, 0] += -p1 - x[1]; M[0, 1] = -x[0]; M[0, 5] = c / tm
    M[1, 1] += -p2; M[1, 3] = p3
    M[2, 2] += -1 / ti; M[3, 2] = 1 / ti; M[3, 3] += -1 / ti
    M[4, 4] += -1 / tm; M[5, 4] = 1 / tm; M[5, 5] += -1 / tm
    return M


@njit(cache=True)
def ekf_predict(x, P, ui, uc, th, Q):
    F = np.eye(NX)
    for _ in range(5):
        F = _jac(x, th) @ F
        x = _substep(x, ui / 5.0, uc / 5.0, th)
    return x, F @ P @ F.T + Q


@njit(cache=True)
def ukf_predict(x, P, ui, uc, th, Q):
    n = NX; lam = 0.0                      # alpha=1, kappa=0 -> lambda=0 (D13)
    Wm0 = lam / (n + lam); Wc0 = Wm0 + 2.0  # beta=2
    Wi = 0.5 / (n + lam)
    A = 0.5 * (P + P.T) * (n + lam)
    w, V = np.linalg.eigh(A)               # robust symmetric square root
    for i in range(n):
        w[i] = np.sqrt(max(w[i], 0.0))
    S = V * w
    Y = np.empty((2 * n + 1, n))
    Y[0] = x
    for i in range(n):
        Y[1 + i] = x + S[:, i]
        Y[1 + n + i] = x - S[:, i]
    for j in range(2 * n + 1):
        y = Y[j].copy()
        for _ in range(5):
            y = _substep(y, ui / 5.0, uc / 5.0, th)
        Y[j] = y
    m = Wm0 * Y[0]
    for j in range(1, 2 * n + 1):
        m = m + Wi * Y[j]
    Pn = Q.copy()
    d = Y[0] - m; Pn += Wc0 * np.outer(d, d)
    for j in range(1, 2 * n + 1):
        d = Y[j] - m; Pn += Wi * np.outer(d, d)
    return m, Pn


@njit(cache=True)
def _predict(kind, x, P, ui, uc, th, Q):
    if kind == 0:
        return ekf_predict(x, P, ui, uc, th, Q)
    return ukf_predict(x, P, ui, uc, th, Q)


@njit(cache=True)
def run_filter(kind, z, ui, uc, basal_dev, th, Q, R, x0, P0, origins, Hmax, store_innov, oracle):
    """Filter over the whole series; at each origin produce 1..Hmax-step forecasts of CGM (mean, var).
    Returns (mean one-step NLL, forecasts mu [n_orig, Hmax], var [n_orig, Hmax], standardised innovations)."""
    N = z.shape[0]
    x = x0.copy(); P = P0.copy()
    h = np.zeros(NX); h[0] = 1.0; h[6] = 1.0           # z = G + b
    I = np.eye(NX)
    mu = np.full((origins.shape[0], Hmax), np.nan); var = np.full((origins.shape[0], Hmax), np.nan)
    innov = np.full(N, np.nan)
    nll = 0.0; nobs = 0; k = 0
    for t in range(N):
        if t > 0:
            x, P = _predict(kind, x, P, ui[t - 1], uc[t - 1], th, Q)
        if not np.isnan(z[t]):
            Ph = P @ h
            S = h @ Ph + R
            y = z[t] - (x[0] + x[6])
            K = Ph / S
            x = x + K * y
            A = I - np.outer(K, h)
            P = A @ P @ A.T + R * np.outer(K, K)       # Joseph form (D36): stays symmetric PSD
            P = 0.5 * (P + P.T)
            nll += 0.5 * (np.log(2 * np.pi * S) + y * y / S); nobs += 1
            if store_innov:
                innov[t] = y / np.sqrt(S)
        while k < origins.shape[0] and origins[k] == t:
            xf = x.copy(); Pf = P.copy()
            for hh in range(Hmax):
                if oracle and t + hh < N:
                    uih, uch = ui[t + hh], uc[t + hh]        # E02 ablation: logged future inputs
                else:
                    uih, uch = basal_dev[t], 0.0             # D6: future boluses/carbs unknown, basal continues
                xf, Pf = _predict(kind, xf, Pf, uih, uch, th, Q)
                mu[k, hh] = xf[0] + xf[6]
                var[k, hh] = Pf[0, 0] + 2 * Pf[0, 6] + Pf[6, 6] + R
            k += 1
    return nll / max(nobs, 1), mu, var, innov


# ----------------------------------------------------------------------------- parameterisation
FIXED = dict(p2=0.025, ti=55.0, tm=40.0)          # D25: Bergman 1979 (p2 order 1e-2/min); Hovorka 2004 t_maxI=55, t_maxG=40 min
FREE = ["log_p1", "log_p3", "log_c", "logit_Gb", "log_qG", "log_qX", "log_qQ", "log_qb", "log_R"]


def _gb(u):
    return GB_LO + (GB_HI - GB_LO) / (1.0 + np.exp(-np.clip(u, -40, 40)))


def theta0(G_mean):
    """D26: initial values from clinical rules of thumb, refined by ML estimation.
    ISF ~40 mg/dL/U and carb factor ~4 mg/dL/g translate to p3 = ISF*p2/(G*ti) and c ~ 4 (see DECISIONS.md)."""
    p3 = 40.0 * FIXED["p2"] / (150.0 * FIXED["ti"])
    q = (float(np.clip(G_mean, GB_LO + 1, GB_HI - 1)) - GB_LO) / (GB_HI - GB_LO)
    return np.array([np.log(0.005), np.log(p3), np.log(4.0), np.log(q / (1 - q)),
                     np.log(1.0), np.log(1e-9), np.log(0.1), np.log(1e-3), np.log(9.0)])


def unpack(v):
    v = np.clip(np.asarray(v, float), -40, 40)      # all entries are log/logit scale -> guards exp() overflow only
    th = np.array([np.exp(v[0]), FIXED["p2"], np.exp(v[1]), FIXED["ti"], FIXED["tm"], np.exp(v[2]), _gb(v[3])])
    Q = np.diag([np.exp(v[4]), np.exp(v[5]), 1e-10, 1e-10, np.exp(v[6]), 1e-10, np.exp(v[7])])
    return th, Q, float(max(np.exp(v[8]), R_MIN))


def init_state(z):
    i = int(np.flatnonzero(~np.isnan(z))[0])
    x0 = np.zeros(NX); x0[0] = z[i]
    P0 = np.diag([400.0, 1e-6, 1.0, 1.0, 100.0, 100.0, 100.0])
    return x0, P0


# D38: population priors (standard two-stage method, robust: median / 1.4826*MAD, SD floor 0.5) computed from the
# E01-v2 EKF estimates on the FIT split of the 12 subjects (notebook cell "Population priors for twin v3").
# Medians: p1 = 0.0130 /min, p3 = 1.68e-5 (SI = p3/p2 = 6.7e-4), c = 1.63, Gb = 202 mg/dL.
PRIOR_IDX = np.array([0, 1, 2, 3])
PRIOR_MEAN = np.array([-4.3417, -10.9918, 0.4908, -0.2037])
PRIOR_SD = np.array([0.5, 0.9345, 0.5109, 0.6092])
TRUST = 10.0                                      # D39: |v - theta0| <= 10 in log/logit units (factor e^10 ~ 2.2e4)


def penalty(v, n_obs, v0):
    """Negative log-prior per observation (MAP = ML + log-prior/N, Pillonetto et al. 2003) + trust-region barrier."""
    v = np.asarray(v, float)
    lp = 0.5 * np.sum(((v[PRIOR_IDX] - PRIOR_MEAN) / PRIOR_SD) ** 2) / max(n_obs, 1)
    ex = np.maximum(np.abs(v - v0) - TRUST, 0.0)
    return lp + np.sum(ex ** 2)


def objective(v, kind, z, ui, uc, bd, origins, horizons, w_ms=1.0, prior=True, v0=None):
    """D24: one-step prediction-error-decomposition NLL + w_ms * multi-step (h in horizons) predictive NLL
    (k-step-ahead prediction-error identification, Ljung 1999 ch. 7). w_ms=0 -> pure one-step ML (E05 ablation).
    prior=True (v3, D38-D39): + negative log-prior per observation + trust-region barrier around v0."""
    v = np.asarray(v, float)
    pen = penalty(v, int(np.sum(~np.isnan(z))), v0 if v0 is not None else theta0(np.nanmean(z))) if prior else 0.0
    th, Q, R = unpack(v)
    x0, P0 = init_state(z)
    try:
        nll1, mu, var, _ = run_filter(kind, z, ui, uc, bd, th, Q, R, x0, P0, origins, max(horizons), False, False)
    except Exception:
        return 1e9
    if w_ms == 0:
        return nll1 + pen if np.isfinite(nll1) else 1e9
    ms = 0.0
    for h in horizons:
        y = z[origins + h]; m = mu[:, h - 1]; s2 = var[:, h - 1]
        if np.any(s2 <= 0) or not np.all(np.isfinite(m)):
            return 1e9
        ms += np.mean(0.5 * (np.log(2 * np.pi * s2) + (y - m) ** 2 / s2))
    f = nll1 + w_ms * ms / len(horizons) + pen
    return f if np.isfinite(f) else 1e9

