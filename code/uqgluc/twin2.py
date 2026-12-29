"""E18 richer physiological twins (decision D65), numba-compiled, run inside an extended Kalman filter with a finite-difference Jacobian.
Equations and constants are taken from the PRIMARY papers (read 2026-12-29), page and equation numbers given:

 model 0 "H04"  Hovorka et al., Physiol. Meas. 25:905-920, 2004:  glucose eq. (1)-(3), gut eq. (4), insulin eq. (5)-(6), insulin action eq. (7),
                constants Table 1, parameter means Table 2.
 model 1 "MVP"  Kanderian et al., J Diabetes Sci Technol 3(5):1047-1057, 2009 (Medtronic Virtual Patient): eq. (1)-(5), sensor delay eq. (10),
                population values from Table 1 (median of the 10 subjects) and the meal peak times in the text (47-78 min).

Our additions (not in the papers, stated so): (a) the sensor reads the interstitial glucose through a first-order lag with the time constant of
Kanderian eq. (10), 10 min, in both models (Hovorka measured plasma glucose); (b) states are kept in physical ranges (glucose 20-600 mg/dL,
masses and insulin non-negative); (c) EGP is not allowed to become negative (1 - x3 floored at 0); (d) body weight is not recorded in OhioT1DM
(every file says 99, a placeholder), so BW = 70 kg is assumed for the per-kg scaling of H04; this is absorbed by the fitted sensitivities;
(e) the filter has no CGM-bias state (E13b showed it is not separately observable).
Units: glucose in mg/dL (1 mmol/L = 18.016 mg/dL), time in minutes, insulin delivery in U per 5-min bin, carbohydrate in g per 5-min bin.
Input convention as twin.py: u[k] is delivered during bin [k, k+1); 5 one-minute Euler sub-steps per bin.
"""
from __future__ import annotations
import numpy as np
from numba import njit

MGDL = 18.016           # mg/dL per mmol/L (glucose 180.16 g/mol)
BW = 70.0               # kg, assumed (see above)
TAU_SEN = 10.0          # min, Kanderian eq. (10)
R_MIN = 1.0

# Hovorka 2004 Table 1 constants
K12, KA1, KA2, KA3, KE, VI, VG_KG, AG, TMAXG = 0.066, 0.006, 0.06, 0.03, 0.138, 0.12, 0.16, 0.8, 40.0
# Hovorka 2004 Table 2 parameter means: SIT, SID, SIE, EGP0, F01, tmaxI
H04_MEAN = np.array([51.2e-4, 8.2e-4, 520e-4, 0.0161, 0.0097, 55.0])
# Kanderian 2009 Table 1, medians over the 10 subjects (our summary of the printed table): tau1, tau2 (min), C_I (ml/min), V_G (dl)
MVP_TAU1, MVP_TAU2, MVP_CI, MVP_VG = 64.0, 46.5, 1295.0, 201.5
# free MVP parameters: S_I, GEZI, EGP, p2, tau_m  (population medians from Table 1 and the text)
MVP_MEAN = np.array([3.9e-4, 2.3e-3, 1.0, 1.02e-2, 60.0])


# ----------------------------------------------------------------------------- model 0: Hovorka 2004
# x = [g1, g2, S1, S2, I, x1, x2, x3, d1, d2, gs]   g in mg/dL (mass/VG * 18.016), d in mg/dL-equivalent, I in mU/L
@njit(cache=True)
def _sub_h04(x, ui, uc, th):
    SIT, SID, SIE, EGP0, F01, tI = th[0], th[1], th[2], th[3], th[4], th[5]
    g1, g2, S1, S2, I, x1, x2, x3, d1, d2, gs = x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], x[8], x[9], x[10]
    G = g1 / MGDL                                                    # mmol/L
    F01c = F01 * MGDL / VG_KG * (1.0 if G >= 4.5 else G / 4.5)       # eq. (2), as mg/dL/min
    FR = 0.003 * (G - 9.0) * MGDL if G >= 9.0 else 0.0               # eq. (3)
    UG = d2 / TMAXG                                                  # eq. (4) as a two-compartment chain
    egp = EGP0 * MGDL / VG_KG * max(1.0 - x3, 0.0)
    u = ui * 1000.0 / BW                                             # mU/kg/min
    uc_f = uc * 100.0 / (VG_KG * BW)                                 # g/min -> mg/dL per min (5.5506 mmol/g * 18.016 / (VG*BW))
    y = np.empty(11)
    y[0] = min(max(g1 + (-F01c - x1 * g1 + K12 * g2 - FR + UG + egp), 20.0), 600.0)    # eq. (1)
    y[1] = max(g2 + (x1 * g1 - (K12 + x2) * g2), 0.0)
    y[2] = max(S1 + (u - S1 / tI), 0.0)                              # eq. (5)
    y[3] = max(S2 + (S1 - S2) / tI, 0.0)
    y[4] = max(I + (S2 / (tI * VI) - KE * I), 0.0)                   # eq. (6)
    y[5] = max(x1 + (-KA1 * x1 + SIT * KA1 * I), 0.0)                # eq. (7), kb_i = S_i * ka_i
    y[6] = max(x2 + (-KA2 * x2 + SID * KA2 * I), 0.0)
    y[7] = max(x3 + (-KA3 * x3 + SIE * KA3 * I), 0.0)
    y[8] = max(d1 + (AG * uc_f - d1 / TMAXG), 0.0)
    y[9] = max(d2 + (d1 - d2) / TMAXG, 0.0)
    y[10] = min(max(gs + (g1 - gs) / TAU_SEN, 20.0), 600.0)
    return y


# ----------------------------------------------------------------------------- model 1: Kanderian 2009 (MVP)
# x = [G, Ieff, Isc, Ip, q1, q2, gs]   Isc, Ip in uU/ml, Ieff in 1/min, q in mg
@njit(cache=True)
def _sub_mvp(x, ui, uc, th):
    SI, GEZI, EGP, p2, tm = th[0], th[1], th[2], th[3], th[4]
    G, Ieff, Isc, Ip, q1, q2, gs = x[0], x[1], x[2], x[3], x[4], x[5], x[6]
    ID = ui * 1.0e6                                                  # U/min -> uU/min
    Ra = q2 / (tm * MVP_VG)                                          # eq. (5) as the equal-time-constant two-compartment chain, mg/dl/min
    y = np.empty(7)
    y[0] = min(max(G + (-(GEZI + Ieff) * G + EGP + Ra), 20.0), 600.0)                # eq. (4)
    y[1] = max(Ieff + (-p2 * Ieff + p2 * SI * Ip), 0.0)                              # eq. (3)
    y[2] = max(Isc + (-Isc / MVP_TAU1 + ID / (MVP_CI * MVP_TAU1)), 0.0)              # eq. (1)
    y[3] = max(Ip + (-Ip / MVP_TAU2 + Isc / MVP_TAU2), 0.0)                          # eq. (2)
    y[4] = max(q1 + (uc * 1000.0 - q1 / tm), 0.0)
    y[5] = max(q2 + (q1 - q2) / tm, 0.0)
    y[6] = min(max(gs + (G - gs) / TAU_SEN, 20.0), 600.0)                            # eq. (10)
    return y


@njit(cache=True)
def _sub(model, x, ui, uc, th):
    if model == 0:
        return _sub_h04(x, ui, uc, th)
    return _sub_mvp(x, ui, uc, th)


@njit(cache=True)
def ekf_predict(model, x, P, ui, uc, th, Q):
    n = x.shape[0]
    xn = x.copy()
    for _ in range(5):
        xn = _sub(model, xn, ui / 5.0, uc / 5.0, th)
    F = np.empty((n, n))
    for j in range(n):
        e = 1e-4 * max(abs(x[j]), 1.0)
        xp = x.copy(); xp[j] += e
        for _ in range(5):
            xp = _sub(model, xp, ui / 5.0, uc / 5.0, th)
        for i in range(n):
            F[i, j] = (xp[i] - xn[i]) / e
    return xn, F @ P @ F.T + Q


@njit(cache=True)
def run_filter2(model, z, ui, uc, ins_future, th, Q, R, x0, P0, origins, Hmax, oracle):
    """EKF over the series; at each origin the 1..Hmax-step forecast of the CGM (mean, variance). The sensor reads the last state (lagged glucose).
    Future boluses and carbohydrates are unknown (zero), future insulin is the basal in force at the origin (ins_future[t], D6)."""
    N = z.shape[0]; n = x0.shape[0]
    x = x0.copy(); P = P0.copy()
    io = n - 1                                                        # observed state: lagged glucose
    mu = np.full((origins.shape[0], Hmax), np.nan); var = np.full((origins.shape[0], Hmax), np.nan)
    nll = 0.0; nobs = 0; k = 0
    for t in range(N):
        if t > 0:
            x, P = ekf_predict(model, x, P, ui[t - 1], uc[t - 1], th, Q)
        if not np.isnan(z[t]):
            S = P[io, io] + R
            y = z[t] - x[io]
            K = P[:, io] / S
            x = x + K * y
            A = np.eye(n); A[:, io] -= K
            P = A @ P @ A.T + R * np.outer(K, K)
            P = 0.5 * (P + P.T)
            x[io] = min(max(x[io], 20.0), 600.0); x[0] = min(max(x[0], 20.0), 600.0)
            nll += 0.5 * (np.log(2 * np.pi * S) + y * y / S); nobs += 1
        while k < origins.shape[0] and origins[k] == t:
            xf = x.copy(); Pf = P.copy()
            for hh in range(Hmax):
                if oracle and t + hh < N:
                    uih, uch = ui[t + hh], uc[t + hh]
                else:
                    uih, uch = ins_future[t], 0.0
                xf, Pf = ekf_predict(model, xf, Pf, uih, uch, th, Q)
                mu[k, hh] = xf[io]; var[k, hh] = Pf[io, io] + R
            k += 1
    return nll / max(nobs, 1), mu, var


# ----------------------------------------------------------------------------- parameterisation, priors, start values
NAMES = {0: ["SIT", "SID", "SIE", "EGP0", "F01", "tmaxI", "qG", "qX", "qD", "R"],
         1: ["SI", "GEZI", "EGP", "p2", "tm", "qG", "qX", "qD", "R"]}
NPAR = {0: 6, 1: 5}                                                    # physiological parameters; the rest are noise terms
PRIOR_SD = {0: np.array([0.7, 0.7, 0.7, 0.3, 0.3, 0.2]),               # log-scale widths: OUR choice (stated in DEFINITION.md)
            1: np.array([0.7, 1.0, 0.4, 0.25, 0.35])}
PRIOR_MEAN = {0: np.log(H04_MEAN), 1: np.log(MVP_MEAN)}


SCALE_IDX = {0: [0, 1, 2], 1: [0]}                                      # sensitivities scaled to match the patient's typical glucose at the start


def equilibrium_glucose(model, th, u_bin, days=3):
    """Sensor glucose (mg/dL) after `days` of constant insulin delivery u_bin (U per 5-min bin) and no meals."""
    x, _ = init_state(model, np.array([120.0]), np.full(288, u_bin))
    for _ in range(days * 288):
        for _ in range(5):
            x = _sub(model, x, u_bin / 5.0, 0.0, th)
    return float(x[-1])


def start_vector(model, z=None, ui=None):
    """Published population values as the starting point and prior mean. If data are given, the insulin sensitivities of the starting point
    (not of the prior) are scaled by one common factor so that the model's steady state with the patient's mean insulin delivery equals
    the patient's median glucose: with the unscaled published values and typical OhioT1DM doses the Hovorka model collapses to the glucose floor
    (E18 check), which is no usable start for the optimiser. Our choice, documented."""
    mean = (H04_MEAN if model == 0 else MVP_MEAN).copy()
    if z is not None:
        target = float(np.nanmedian(z)); u_bin = float(np.nanmean(ui))
        lo, hi = np.log(0.02), np.log(3.0)
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            th = mean.copy(); th[SCALE_IDX[model]] *= np.exp(mid)
            if equilibrium_glucose(model, th, u_bin) > target:
                lo = mid                                              # glucose too high -> more insulin action
            else:
                hi = mid
        mean[SCALE_IDX[model]] *= np.exp(0.5 * (lo + hi))
    noise = np.log([1.0, 1e-8, 1.0, 9.0])
    return np.concatenate([np.log(mean), noise])


def unpack(model, v):
    v = np.clip(np.asarray(v, float), -40, 40)
    k = NPAR[model]
    th = np.exp(v[:k])
    qG, qX, qD, R = np.exp(v[k]), np.exp(v[k + 1]), np.exp(v[k + 2]), float(max(np.exp(v[k + 3]), R_MIN))
    if model == 0:      # [g1, g2, S1, S2, I, x1, x2, x3, d1, d2, gs]
        Q = np.diag([qG, 1e-6, 1e-10, 1e-10, 1e-8, qX, qX, qX, qD, 1e-10, 1e-10])
    else:               # [G, Ieff, Isc, Ip, q1, q2, gs]
        Q = np.diag([qG, qX, 1e-10, 1e-10, qD * MVP_VG ** 2, 1e-10, 1e-10])   # q1 is in mg: scale the gut noise by VG^2 to match H04's mg/dL units
    return th, Q, R


def init_state(model, z, ui, n_day=288):
    """Warm start at an approximate equilibrium with the insulin delivered during the first day (our choice; documented)."""
    i = int(np.flatnonzero(~np.isnan(z))[0])
    u0 = float(np.nanmean(ui[:n_day])) / 5.0                          # U/min
    g = float(z[i])
    if model == 0:
        S = u0 * 1000.0 / BW * 55.0
        I = (u0 * 1000.0 / BW) / (KE * VI)
        x1, x2, x3 = 51.2e-4 * I, 8.2e-4 * I, 520e-4 * I
        g2 = g * x1 / (K12 + x2)
        x0 = np.array([g, g2, S, S, I, x1, x2, x3, 0.0, 0.0, g])
        P0 = np.diag([400.0, 400.0, 100.0, 100.0, 100.0, 1e-3, 1e-4, 1e-3, 100.0, 100.0, 400.0])
    else:
        Isc = u0 * 1.0e6 / MVP_CI; Ip = Isc
        x0 = np.array([g, 3.9e-4 * Ip, Isc, Ip, 0.0, 0.0, g])
        P0 = np.diag([400.0, 1e-4, 100.0, 100.0, 1e5, 1e5, 400.0])
    return x0, P0


# ----------------------------------------------------------------------------- objective (MAP, as D24/D38 but with published priors)
def penalty(model, v, n_obs):
    """Negative log-prior per observation (exact Bayesian weight) of the physiological parameters; log-normal around the published values."""
    k = NPAR[model]
    return 0.5 * np.sum(((np.asarray(v[:k], float) - PRIOR_MEAN[model]) / PRIOR_SD[model]) ** 2) / max(n_obs, 1)


def objective(v, model, z, ui, uc, fut, origins, horizons, w_ms=1.0):
    v = np.asarray(v, float)
    n_obs = int(np.sum(~np.isnan(z)))
    th, Q, R = unpack(model, v)
    x0, P0 = init_state(model, z, ui)
    try:
        nll1, mu, var = run_filter2(model, z, ui, uc, fut, th, Q, R, x0, P0, origins, max(horizons), False)
    except Exception:
        return 1e9
    ms = 0.0
    for h in horizons:
        y = z[origins + h]; m = mu[:, h - 1]; s2 = var[:, h - 1]
        if np.any(s2 <= 0) or not np.all(np.isfinite(m)):
            return 1e9
        ms += np.mean(0.5 * (np.log(2 * np.pi * s2) + (y - m) ** 2 / s2))
    f = nll1 + w_ms * ms / len(horizons) + penalty(model, v, n_obs)
    return f if np.isfinite(f) else 1e9
