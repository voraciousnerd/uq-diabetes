"""State-space digital-twin filters: linear KF, Bergman EKF and Bergman UKF."""
from __future__ import annotations
import numpy as np, pandas as pd
from scipy.optimize import minimize
from .data import DT, HORIZONS, make_origins


# =============================================================================
# 2. State-space filters (shared machinery)
# =============================================================================
class _Filter:
    """Kalman-type filter with a linear observation z = H x + noise(R)."""
    input_cols: list
    name: str

    # subclasses implement: predict(x,P,u) -> (x,P); init_state(z0); set_theta(theta); theta0()
    def run(self, z, U, store=True):
        N = len(z)
        first = int(np.flatnonzero(~np.isnan(z))[0])
        x, P = self.init_state(z[first])
        H, R = self.H, self.R
        nll, n_obs = 0.0, 0
        xs = np.full((N, len(x)), np.nan) if store else None
        Ps = np.full((N, len(x), len(x)), np.nan) if store else None
        innov = np.full(N, np.nan) if store else None
        if store:
            xs[first], Ps[first] = x, P
        for t in range(first + 1, N):
            x, P = self.predict(x, P, U[t])
            if not np.isnan(z[t]):
                y = z[t] - H @ x                           # innovation
                PHt = P @ H
                S = H @ PHt + R
                K = PHt / S                                # Kalman gain
                x = x + K * y
                P = P - np.outer(K, PHt)
                P = 0.5 * (P + P.T)
                nll += 0.5 * (np.log(2 * np.pi * S) + y * y / S)
                n_obs += 1
                if store:
                    innov[t] = y / np.sqrt(S)             # standardised innovation
            if store:
                xs[t], Ps[t] = x, P
        return xs, Ps, nll / max(n_obs, 1), innov

    def forecast(self, x, P, Ufut):
        mus, vs = [], []
        for u in Ufut:
            x, P = self.predict(x, P, u)
            mus.append(self.H @ x)
            vs.append(self.H @ P @ self.H + self.R)
        return np.array(mus), np.array(vs)

    def fit(self, z, U, max_steps=3000, maxiter=300, horizons=HORIZONS, ms_weight=1.0,
            stride=12, verbose=True):
        """
        Maximise innovation likelihood (one-step) + ms_weight * multi-horizon forecast likelihood.
        The second term matters: one-step likelihood alone leaves long-horizon behaviour
        (trend decay, drift) unconstrained and gives poor 30/60-min forecasts.
        """
        z, U = z[:max_steps], U[:max_steps]
        Hm = max(horizons)
        origins = make_origins(z, 1, horizons)[24::stride]

        def obj(theta):
            try:
                self.set_theta(theta)
                xs, Ps, nll, _ = self.run(z, U, store=ms_weight > 0)
                if ms_weight > 0 and len(origins):
                    ms = 0.0
                    for t in origins:
                        m, v = self.forecast(xs[t], Ps[t], U[t + 1:t + Hm + 1])
                        for h in horizons:
                            ms += 0.5 * (np.log(2 * np.pi * v[h - 1]) + (z[t + h] - m[h - 1]) ** 2 / v[h - 1])
                    nll = nll + ms_weight * ms / (len(origins) * len(horizons))
                return nll if np.isfinite(nll) else 1e9
            except Exception:
                return 1e9

        th0 = self.theta0()
        f0 = obj(th0)                      # (obj mutates the model, so evaluate before fitting)
        res = minimize(obj, th0, method="Nelder-Mead",
                       options=dict(maxiter=maxiter, xatol=1e-3, fatol=1e-4))
        self.set_theta(res.x)              # must come last
        if verbose:
            print(f"  [{self.name}] objective {f0:.3f} -> {res.fun:.3f} ({res.nit} it)")
        return self


class LinearKF(_Filter):
    """
    x = [G, v, b]  : glucose, trend (mg/dL/min), CGM bias (the paper's 'drift' state d).
    G+ = G + dt v ; v+ = a v + k_i*ins_eff + k_c*carb_eff ; b+ = b ;  z = G + b + e
    """
    name = "KF"
    input_cols = ["ins_eff", "carb_eff"]
    NAMES = ["lq_g", "lq_v", "lq_b", "lr", "a", "k_ins", "k_carb"]

    def __init__(self, theta=None):
        self.set_theta(self.theta0() if theta is None else theta)

    def theta0(self):
        return np.array([0.0, -3.0, -6.0, 3.0, 0.8, -2.0, 0.5])

    def set_theta(self, th):
        self.theta = np.asarray(th, float)
        qg, qv, qb, lr, a, ki, kc = self.theta
        a = float(np.clip(a, 0.0, 0.995))
        self.F = np.array([[1, DT, 0], [0, a, 0], [0, 0, 1.0]])
        self.B = np.array([[0, 0], [ki, kc], [0, 0.0]])
        self.Q = np.diag(np.exp([qg, qv, qb]))
        self.R = float(np.exp(lr))
        self.H = np.array([1.0, 0.0, 1.0])

    def init_state(self, z0):
        return np.array([z0, 0.0, 0.0]), np.diag([100.0, 1.0, 25.0])

    def predict(self, x, P, u):
        return self.F @ x + self.B @ u, self.F @ P @ self.F.T + self.Q


class BergmanEKF(_Filter):
    """
    Extended KF on a Bergman minimal model + subcutaneous insulin chain + 2-compartment gut.
    x = [G, X, Isc, Ip, D1, D2, b]
        G   glucose (mg/dL)                  X   remote insulin action (1/min, deviation)
        Isc sc insulin (U, deviation)        Ip  plasma insulin (U, deviation)
        D1,D2 gut compartments (g)           b   CGM bias (mg/dL)
    dG/dt = -p1 (G-Gb) - X G + c D2/tau_m      dX/dt = -p2 X + p3 Ip
    dIsc  = -Isc/tau_i + u_ins                 dIp   = (Isc-Ip)/tau_i
    dD1   = -D1/tau_m + u_carb                 dD2   = (D1-D2)/tau_m
    Integrated with 1-min Euler sub-steps; the state-transition Jacobian is the product of
    the sub-step Jacobians (analytic, so no finite differences).
    """
    name = "EKF"
    input_cols = ["ins_rate", "carb_rate"]
    FREE = ["p1", "p3", "c", "Gb", "q_G", "q_X", "q_D", "q_b", "R"]
    DEFAULT = dict(p1=0.005, p2=0.02, p3=1.5e-4, tau_i=55.0, tau_m=40.0, c=4.0, Gb=130.0,
                   q_G=0.5, q_X=1e-8, q_D=0.5, q_b=1e-3, R=25.0)
    LOG = {"p1", "p3", "c", "q_G", "q_X", "q_D", "q_b", "R"}      # others are raw
    nx = 7

    def __init__(self, fixed=None, theta=None):
        self.par = dict(self.DEFAULT)
        if fixed:
            self.par.update(fixed)
        self.set_theta(self.theta0() if theta is None else theta)

    def theta0(self):
        return np.array([np.log(self.par[k]) if k in self.LOG else self.par[k] for k in self.FREE])

    def set_theta(self, th):
        self.theta = np.asarray(th, float)
        for k, v in zip(self.FREE, self.theta):
            self.par[k] = float(np.exp(np.clip(v, -30, 15))) if k in self.LOG else float(v)
        p = self.par
        self.R = p["R"]
        self.H = np.zeros(self.nx); self.H[0] = 1.0; self.H[6] = 1.0
        self.Q = np.diag([p["q_G"], p["q_X"], 1e-8, 1e-8, p["q_D"], 1e-8, p["q_b"]])
        # constant part of the continuous Jacobian
        A = np.zeros((self.nx, self.nx))
        A[0, 5] = p["c"] / p["tau_m"]
        A[1, 1] = -p["p2"]; A[1, 3] = p["p3"]
        A[2, 2] = -1 / p["tau_i"]
        A[3, 2] = 1 / p["tau_i"]; A[3, 3] = -1 / p["tau_i"]
        A[4, 4] = -1 / p["tau_m"]
        A[5, 4] = 1 / p["tau_m"]; A[5, 5] = -1 / p["tau_m"]
        self._M0 = np.eye(self.nx) + A           # 1-min Euler step matrix (G-dependent entries added later)

    def init_state(self, z0):
        x = np.zeros(self.nx); x[0] = z0
        return x, np.diag([100.0, 1e-6, 1.0, 1.0, 25.0, 25.0, 25.0])

    def predict(self, x, P, u, nsub=DT):
        p = self.par
        p1, p2, p3, ti, tm, c, Gb = (p[k] for k in ["p1", "p2", "p3", "tau_i", "tau_m", "c", "Gb"])
        x = x.copy()
        Phi = np.eye(self.nx)
        for _ in range(nsub):                    # 1-minute Euler steps
            G, X, Isc, Ip, D1, D2, b = x
            M = self._M0.copy()
            M[0, 0] = 1 - p1 - X
            M[0, 1] = -G
            Phi = M @ Phi
            x = np.array([G + (-p1 * (G - Gb) - X * G + c * D2 / tm),
                          X + (-p2 * X + p3 * Ip),
                          Isc + (-Isc / ti + u[0]),
                          Ip + (Isc - Ip) / ti,
                          max(D1 + (-D1 / tm + u[1]), 0.0),
                          max(D2 + (D1 - D2) / tm, 0.0),
                          b])
            x[0] = min(max(x[0], 20.0), 600.0)
        return x, Phi @ P @ Phi.T + self.Q


class BergmanUKF(BergmanEKF):
    """
    Unscented KF on the same Bergman digital twin as BergmanEKF.
    Only the time update differs: 2n+1 sigma points are propagated through the nonlinear
    1-min Euler dynamics (no Jacobian, captures the bilinear X*G term to 2nd order).
    The observation z = G + b is linear, so the inherited linear update is exact.
    alpha=1, kappa=0 keeps all sigma-point weights non-negative (numerically robust).
    """
    name = "UKF"
    alpha, beta, kappa = 1.0, 2.0, 0.0

    def _f(self, S, u, nsub=DT):
        """Vectorised propagation of sigma points S (m, nx) over one 5-min step."""
        p = self.par
        p1, p2, p3, ti, tm, c, Gb = (p[k] for k in ["p1", "p2", "p3", "tau_i", "tau_m", "c", "Gb"])
        S = S.copy()
        for _ in range(nsub):
            G, X, Isc, Ip, D1, D2, b = S.T
            S = np.stack([np.clip(G + (-p1 * (G - Gb) - X * G + c * D2 / tm), 20.0, 600.0),
                          X + (-p2 * X + p3 * Ip),
                          Isc + (-Isc / ti + u[0]),
                          Ip + (Isc - Ip) / ti,
                          np.maximum(D1 + (-D1 / tm + u[1]), 0.0),
                          np.maximum(D2 + (D1 - D2) / tm, 0.0),
                          b], 1)
        return S

    def predict(self, x, P, u):
        n = self.nx
        lam = self.alpha ** 2 * (n + self.kappa) - n
        try:
            Lc = np.linalg.cholesky((n + lam) * P + 1e-12 * np.eye(n))
        except np.linalg.LinAlgError:
            w, V = np.linalg.eigh(0.5 * (P + P.T))
            Lc = V * np.sqrt(np.clip((n + lam) * w, 0, None))
        S = np.vstack([x, x + Lc.T, x - Lc.T])
        Wm = np.full(2 * n + 1, 0.5 / (n + lam)); Wc = Wm.copy()
        Wm[0] = lam / (n + lam); Wc[0] = Wm[0] + (1 - self.alpha ** 2 + self.beta)
        Y = self._f(S, u)
        m = Wm @ Y
        d = Y - m
        return m, (d.T * Wc) @ d + self.Q


MODELS = {"KF": LinearKF, "EKF": BergmanEKF, "UKF": BergmanUKF}


def filter_latency(model, df, n_steps=2000, horizon=12):
    """Wall-clock cost (ms) of one filter step (predict+update) and of one h-step forecast."""
    import time
    z = df["cgm"].values[:n_steps]; U = df[model.input_cols].values[:n_steps]
    t0 = time.perf_counter(); xs, Ps, _, _ = model.run(z, U, store=True); t1 = time.perf_counter()
    ok = np.flatnonzero(~np.isnan(xs[:, 0]))[50:50 + 200]
    ok = ok[ok + horizon < len(U)]
    t2 = time.perf_counter()
    for t in ok:
        model.forecast(xs[t], Ps[t], U[t + 1:t + horizon + 1])
    t3 = time.perf_counter()
    return dict(step_ms=1e3 * (t1 - t0) / len(z), forecast_ms=1e3 * (t3 - t2) / max(len(ok), 1))


# =============================================================================
# 3. Filter / baseline predictions
# =============================================================================
def filter_predictions(model, df, origins, horizons=HORIZONS):
    """Filter once over df, then h-step forecasts (mean, variance of measured CGM) at each origin."""
    z = df["cgm"].values
    U = df[model.input_cols].values
    xs, Ps, _, innov = model.run(z, U, store=True)
    Hm = max(horizons)
    mu = np.zeros((len(origins), len(horizons))); var = np.zeros_like(mu)
    for i, t in enumerate(origins):
        m, v = model.forecast(xs[t], Ps[t], U[t + 1:t + Hm + 1])
        for j, h in enumerate(horizons):
            mu[i, j], var[i, j] = m[h - 1], v[h - 1]
    return mu, var, innov


def persistence_predictions(df, origins, resid_var, horizons=HORIZONS):
    """Last-value-carried-forward baseline with a constant (train-estimated) variance."""
    z = df["cgm"].values
    mu = np.repeat(z[origins][:, None], len(horizons), 1)
    return mu, np.tile(resid_var, (len(origins), 1))


def targets(df, origins, horizons=HORIZONS):
    return df["cgm"].values[origins[:, None] + np.array(horizons)[None, :]]


def filters_for_patient(p, L=12, horizons=HORIZONS, maxiter=300, models=("KF", "EKF", "UKF")):
    """Fit each filter on the patient's training part; forecast on validation and test origins.
    Also records fit time and per-step / per-forecast latency (real-time feasibility)."""
    import time
    z = p.full.cgm.values
    o_val = make_origins(z, L, horizons, lo=p.split)
    o_te = make_origins(p.test.cgm.values, L, horizons)
    out = dict(pid=p.pid, o_val=o_val, o_te=o_te, models={})
    for name in models:
        M = MODELS[name]()
        t0 = time.perf_counter()
        M.fit(z[:p.split], p.full[M.input_cols].values[:p.split], maxiter=maxiter, verbose=False)
        fit_s = time.perf_counter() - t0
        mu_v, var_v, _ = filter_predictions(M, p.full, o_val, horizons)
        mu_t, var_t, inn = filter_predictions(M, p.test, o_te, horizons)
        out["models"][M.name] = dict(theta=M.theta, par=getattr(M, "par", None),
                                     val=(mu_v, var_v), test=(mu_t, var_t), innov=inn,
                                     fit_s=fit_s, **filter_latency(M, p.test))
    return out


def run_filters(patients, n_jobs=1, **kw):
    """Per-patient (personalised) filters; set n_jobs>1 to parallelise over patients."""
    if n_jobs == 1:
        return [filters_for_patient(p, **kw) for p in patients]
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    with ProcessPoolExecutor(n_jobs) as ex:
        return list(ex.map(partial(filters_for_patient, **kw), patients))

