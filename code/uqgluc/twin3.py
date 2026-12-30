"""E18 arm RBG: the ReplayBG twin model (Cappon et al., IEEE Trans Biomed Eng 70(11):3227-3238, 2023) inside our extended Kalman filter (decision D67).
Equations from the paper (read 2026-12-30): subcutaneous insulin eq. (1), oral glucose eq. (2)-(3), glucose-insulin kinetics eq. (4), risk function
eq. (5), fixed values (VI 0.126 l/kg, ke 0.127 /min, beta 8 min, f 0.9, VG 1.45 dl/kg, alpha 7 min, r1 1.4407, r2 0.8124 [r1, r2 from the public code, the
paper gives only the rounded 1.44/0.81], Gth 60 mg/dL). Free parameters = the paper's eight: SG, SI, p2, Gb, kd, ka2, kabs, kempt.
Prior means / widths from the public code (py_replay_bg, model_parameters_t1d.py and logpriors_t1d.py, read 2026-12-30): SG 0.025 (log-sd 0.5), SI 10.35e-4/VG
(Gamma shape 3.3 -> log-sd ~0.55), p2 0.012 (sqrt(p2) ~ N(0.11, 0.004) -> log-sd 0.073), Gb N(119.13, 7.11) on [70, 180], kd 0.026 (0.62), ka2 0.014 (0.43),
kabs 0.012 (1.44), kempt 0.18 (0.71). As in D24/D38 the prior enters the objective with weight 1/n_obs (exact Bayes), i.e. as a MAP fit, not MCMC.

Differences to the paper, stated so: (a) discrete backward-Euler step of 1 min as in the public code (unconditionally stable); (b) both stomach compartments use
kempt as in paper eq. (2) (the public code uses a fixed kgri = 0.18 for the first); (c) the risk threshold is the fitted Gb as in paper eq. (5);
(d) BW = 70 kg assumed (OhioT1DM weight field is a placeholder); (e) the 8-min insulin delay is applied to the insulin series before the filter
(run_e18_twins.py, linear interpolation between 5-min bins); (f) no CGM-bias state and noise on G, X and the stomach (our filter terms), the sensor reads IG
(paper: IG is the noise-free CGM); (g) Ipb = steady-state plasma insulin of the patient's mean basal rate, as in the code.
State order: [G, X, Isc1, Isc2, Ip, Qsto1, Qsto2, Qgut, IG]; the observed state is the last (IG), the glucose state the first, as in twin2.py.
Units: glucose mg/dL, time min, insulin delivery U per 5-min bin, carbohydrate g per 5-min bin; inside the model insulin mU/kg/min, carbohydrate mg/kg/min.
"""
from __future__ import annotations
import numpy as np
from numba import njit

BW = 70.0
R_MIN = 1.0
VG, VI, KE, ALPHA, FABS, R1, R2, GTH = 1.45, 0.126, 0.127, 7.0, 0.9, 1.4407, 0.8124, 60.0
KD_DEF, KA2_DEF = 0.026, 0.014
# free parameters (order of th): SG, SI, p2, Gb, kd, ka2, kabs, kempt ; th[8] = Ipb (data-dependent, appended by unpack)
MEAN = np.array([0.025, 10.35e-4 / VG, 0.012, 119.13, 0.026, 0.014, 0.012, 0.18])
LOG_SD = np.array([0.5, 0.55, 0.073, np.nan, 0.6187, 0.4274, 1.4396, 0.7069])
GB_LO, GB_HI, GB_MU, GB_SD = 70.0, 180.0, 119.13, 7.11
NAMES = {0: ["SG", "SI", "p2", "Gb_logit", "kd", "ka2", "kabs", "kempt", "qG", "qX", "qD", "R"]}
NPAR = {0: 8}
IPB = [0.0]                                    # set per patient by run_e18_twins.py (mU/l)


def ipb_from_basal(fut):
    """Steady-state plasma insulin (mU/l) of the mean basal infusion (fut: basal U per 5-min bin): u2ss / ke / VI (paper units)."""
    u = float(np.nanmean(fut)) / 5.0 * 1000.0 / BW           # mU/kg/min
    return u / (VI * KE)


@njit(cache=True)
def _sub_rbg(x, ui, uc, th):
    SG, SI, p2, Gb, kd, ka2, kabs, kempt, Ipb = th[0], th[1], th[2], th[3], th[4], th[5], th[6], th[7], th[8]
    I = ui * 1000.0 / BW
    cho = uc * 1000.0 / BW
    gp = x[0]
    if gp >= Gb:
        risk = 1.0
    elif gp >= GTH:
        d = np.log(gp) ** R2 - np.log(Gb) ** R2
        risk = 1.0 + 10.0 * R1 * d * d
    else:
        d = np.log(GTH) ** R2 - np.log(Gb) ** R2
        risk = 1.0 + 10.0 * R1 * d * d
    y = np.empty(9)
    qs1 = max((x[5] + cho) / (1.0 + kempt), 0.0)
    qs2 = max((x[6] + kempt * qs1) / (1.0 + kempt), 0.0)
    qg = max((x[7] + kempt * qs2) / (1.0 + kabs), 0.0)
    i1 = max((x[2] + I / VI) / (1.0 + kd), 0.0)
    i2 = max((x[3] + kd * i1) / (1.0 + ka2), 0.0)
    ip = max((x[4] + ka2 * i2) / (1.0 + KE), 0.0)
    X = (x[1] + p2 * SI * (ip - Ipb)) / (1.0 + p2)
    ra = FABS * kabs * qg
    G = (gp + SG * Gb + ra / VG) / (1.0 + SG + risk * X)
    G = min(max(G, 20.0), 600.0)
    y[0] = G; y[1] = X; y[2] = i1; y[3] = i2; y[4] = ip; y[5] = qs1; y[6] = qs2; y[7] = qg
    y[8] = min(max((ALPHA * x[8] + G) / (1.0 + ALPHA), 20.0), 600.0)
    return y


@njit(cache=True)
def ekf_predict(x, P, ui, uc, th, Q):
    n = x.shape[0]
    xn = x.copy()
    for _ in range(5):
        xn = _sub_rbg(xn, ui / 5.0, uc / 5.0, th)
    F = np.empty((n, n))
    for j in range(n):
        e = 1e-4 * max(abs(x[j]), 1.0)
        xp = x.copy(); xp[j] += e
        for _ in range(5):
            xp = _sub_rbg(xp, ui / 5.0, uc / 5.0, th)
        for i in range(n):
            F[i, j] = (xp[i] - xn[i]) / e
    return xn, F @ P @ F.T + Q


@njit(cache=True)
def run_filter3(z, ui, uc, ins_future, th, Q, R, x0, P0, origins, Hmax):
    """As twin2.run_filter2 (no oracle): EKF over the series, at each origin the 1..Hmax-step CGM forecast (mean, variance)."""
    N = z.shape[0]; n = x0.shape[0]
    x = x0.copy(); P = P0.copy()
    io = n - 1
    mu = np.full((origins.shape[0], Hmax), np.nan); var = np.full((origins.shape[0], Hmax), np.nan)
    nll = 0.0; nobs = 0; k = 0
    for t in range(N):
        if t > 0:
            x, P = ekf_predict(x, P, ui[t - 1], uc[t - 1], th, Q)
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
                xf, Pf = ekf_predict(xf, Pf, ins_future[t], 0.0, th, Q)
                mu[k, hh] = xf[io]; var[k, hh] = Pf[io, io] + R
            k += 1
    return nll / max(nobs, 1), mu, var


def _sigm(v):
    return 1.0 / (1.0 + np.exp(-v))


def start_vector(model=0, z=None, ui=None):
    v = np.log(MEAN[:8].copy())
    p = (GB_MU - GB_LO) / (GB_HI - GB_LO); v[3] = np.log(p / (1 - p))         # Gb on a logit scale inside [70, 180]
    return np.concatenate([v, np.log([1.0, 1e-8, 1.0, 9.0])])


R_FIX = [None]          # E21 (D73): if set, the CGM noise variance is held at this value instead of being fitted


def unpack(model, v):
    v = np.clip(np.asarray(v, float), -40, 40)
    th = np.exp(v[:8]); th[3] = GB_LO + (GB_HI - GB_LO) * _sigm(v[3])
    qG, qX, qD = np.exp(v[8]), np.exp(v[9]), np.exp(v[10])
    R = float(R_FIX[0]) if R_FIX[0] is not None else float(max(np.exp(v[11]), R_MIN))
    Q = np.diag([qG, qX, 1e-10, 1e-10, 1e-8, qD * (1000.0 / BW) ** 2, 1e-10, 1e-10, 1e-10])
    return np.append(th, IPB[0]), Q, R


def init_state(model, z, ui, n_day=288):
    i = int(np.flatnonzero(~np.isnan(z))[0]); g = float(z[i]); ip = IPB[0]
    i2 = ip * KE / KA2_DEF; i1 = i2 * KA2_DEF / KD_DEF
    x0 = np.array([g, 0.0, i1, i2, ip, 0.0, 0.0, 0.0, g])
    P0 = np.diag([400.0, 1e-4, 100.0, 100.0, 100.0, 1e4, 1e4, 1e4, 400.0])
    return x0, P0


def run_filter2(model, z, ui, uc, fut, th, Q, R, x0, P0, origins, Hmax, oracle):
    return run_filter3(z, ui, uc, fut, th, Q, R, x0, P0, origins, Hmax)


def penalty(v, n_obs):
    """Negative log-prior per observation (weight 1/n_obs): log-normal for all but Gb, truncated-normal for Gb (value on the mapped scale)."""
    v = np.asarray(v, float)
    t = [0, 1, 2, 4, 5, 6, 7]
    pen = np.sum(((v[t] - np.log(MEAN[t])) / LOG_SD[t]) ** 2)
    gb = GB_LO + (GB_HI - GB_LO) * _sigm(v[3])
    pen += ((gb - GB_MU) / GB_SD) ** 2
    return 0.5 * pen / max(n_obs, 1)


def objective(v, model, z, ui, uc, fut, origins, horizons, w_ms=1.0):
    v = np.asarray(v, float)
    n_obs = int(np.sum(~np.isnan(z)))
    th, Q, R = unpack(model, v)
    x0, P0 = init_state(model, z, ui)
    try:
        nll1, mu, var = run_filter3(z, ui, uc, fut, th, Q, R, x0, P0, origins, max(horizons))
    except Exception:
        return 1e9
    ms = 0.0
    for h in horizons:
        y = z[origins + h]; m = mu[:, h - 1]; s2 = var[:, h - 1]
        if np.any(s2 <= 0) or not np.all(np.isfinite(m)):
            return 1e9
        ms += np.mean(0.5 * (np.log(2 * np.pi * s2) + (y - m) ** 2 / s2))
    f = nll1 + w_ms * ms / len(horizons) + penalty(v, n_obs)
    return f if np.isfinite(f) else 1e9
