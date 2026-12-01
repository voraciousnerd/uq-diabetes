"""
ohio_uq.py - Uncertainty quantification for glucose forecasting on OhioT1DM:
state-space filters (linear KF, Bergman-minimal-model EKF) vs. neural nets
(heteroscedastic LSTM, MC dropout, deep ensemble) + conformal calibration.

Conventions
-----------
* 5-minute grid; index t is a grid step. Horizons are in steps (6 = 30 min, 12 = 60 min).
* Insulin inputs are *deviations from the patient's reference basal rate*, so that
  the models have an equilibrium (a constant basal infusion does nothing).
* A filter step at index t = predict with U[t], then update with z[t] (if present).
  A forecast from origin t uses the post-update state at t and U[t+1 .. t+h].
"""
from __future__ import annotations
import numpy as np, pandas as pd
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from scipy.optimize import minimize
from scipy.stats import norm

DT = 5                                   # minutes per grid step
TSF = "%d-%m-%Y %H:%M:%S"                # OhioT1DM timestamp format
HORIZONS = (6, 12)                       # 30 and 60 minutes


# =============================================================================
# 1. Data loading
# =============================================================================
def _ts(s):
    return pd.to_datetime(s, format=TSF)


def load_patient(path, u_ref=None):
    """Parse one OhioT1DM XML file onto a 5-minute grid. CGM gaps stay NaN."""
    root = ET.parse(path).getroot()

    def events(tag):
        node = root.find(tag)
        return [] if node is None else list(node)

    cgm = pd.Series({_ts(e.get("ts")): float(e.get("value"))
                     for e in events("glucose_level")}, dtype=float).sort_index()
    idx = pd.date_range(cgm.index.min().floor("5min"),
                        cgm.index.max().ceil("5min"), freq="5min")
    df = pd.DataFrame(index=idx)
    df["cgm"] = cgm.resample("5min").mean().reindex(idx)

    # basal: step function; temp_basal overrides it during [ts_begin, ts_end)
    b = pd.Series({_ts(e.get("ts")): float(e.get("value"))
                   for e in events("basal")}, dtype=float).sort_index()
    if len(b):
        basal = b.reindex(b.index.union(idx)).ffill().reindex(idx).bfill()
    else:
        basal = pd.Series(0.0, index=idx)
    for e in events("temp_basal"):
        m = (idx >= _ts(e.get("ts_begin"))) & (idx < _ts(e.get("ts_end")))
        basal[m] = float(e.get("value"))
    df["basal"] = basal.values

    # NOTE: extended ("square"/"dual") boluses are treated as instantaneous here.
    bol = pd.Series({_ts(e.get("ts_begin")): float(e.get("dose"))
                     for e in events("bolus")}, dtype=float)
    df["bolus"] = bol.resample("5min").sum().reindex(idx).fillna(0.0) if len(bol) else 0.0
    meal = pd.Series({_ts(e.get("ts")): float(e.get("carbs"))
                      for e in events("meal")}, dtype=float)
    df["carbs"] = meal.resample("5min").sum().reindex(idx).fillna(0.0) if len(meal) else 0.0
    return add_inputs(df, u_ref)


def _gamma_kernel(peak_min, length_min, dt=DT):
    t = np.arange(0, length_min, dt, dtype=float)
    k = (t / peak_min ** 2) * np.exp(-t / peak_min)
    return k / k.sum()


def add_inputs(df, u_ref=None):
    """Derived inputs. u_ref = reference basal (U/h); use the TRAIN median for test files."""
    df = df.copy()
    u_ref = float(df["basal"].median()) if u_ref is None else float(u_ref)
    df.attrs["u_ref"] = u_ref
    ins_dev = df["bolus"].values + (df["basal"].values - u_ref) * DT / 60.0   # U per step
    # (a) convolved inputs for the linear KF / DNN
    df["ins_eff"] = np.convolve(ins_dev, _gamma_kernel(75, 360))[:len(df)]
    df["carb_eff"] = np.convolve(df["carbs"].values, _gamma_kernel(40, 240))[:len(df)]
    # (b) raw rates for the EKF (it models absorption itself)
    df["ins_rate"] = ins_dev / DT          # U/min
    df["carb_rate"] = df["carbs"].values / DT   # g/min
    return df


@dataclass
class Patient:
    pid: str
    full: pd.DataFrame        # whole training file (train + val portion)
    split: int                # first index of the validation portion
    test: pd.DataFrame        # held-out test file


def load_dataset(data_dir, val_frac=0.2, pids=None):
    """Pairs {pid}-ws-training.xml / {pid}-ws-testing.xml found anywhere under data_dir."""
    data_dir = Path(data_dir)
    pats = []
    for tr in sorted(data_dir.rglob("*-ws-training.xml")):
        pid = tr.name.split("-")[0]
        te = next(iter(data_dir.rglob(f"{pid}-ws-testing.xml")), None)
        if te is None or (pids and pid not in pids):
            continue
        full = load_patient(tr)
        u_ref = full.attrs["u_ref"]
        pats.append(Patient(pid, full, int(len(full) * (1 - val_frac)), load_patient(te, u_ref)))
    return pats


def make_origins(z, L=12, horizons=HORIZONS, lo=0, hi=None):
    """Forecast origins t where the last L CGM values and all targets t+h exist."""
    N = len(z); Hm = max(horizons); hi = N if hi is None else hi
    ok = ~np.isnan(z)
    past = np.convolve(ok.astype(int), np.ones(L, int), "full")[:N] == L      # z[t-L+1..t] all present
    t = np.arange(N)
    good = past & (t >= lo) & (t < hi) & (t + Hm < N)
    for h in horizons:
        good &= np.r_[ok[h:], np.zeros(h, bool)]
    return np.flatnonzero(good)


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


def filters_for_patient(p, L=12, horizons=HORIZONS, maxiter=300):
    """Fit KF and EKF on the patient's training part; forecast on validation and test origins."""
    z = p.full.cgm.values
    o_val = make_origins(z, L, horizons, lo=p.split)
    o_te = make_origins(p.test.cgm.values, L, horizons)
    out = dict(pid=p.pid, o_val=o_val, o_te=o_te, models={})
    for M in (LinearKF(), BergmanEKF()):
        M.fit(z[:p.split], p.full[M.input_cols].values[:p.split], maxiter=maxiter, verbose=False)
        mu_v, var_v, _ = filter_predictions(M, p.full, o_val, horizons)
        mu_t, var_t, inn = filter_predictions(M, p.test, o_te, horizons)
        out["models"][M.name] = dict(theta=M.theta, par=getattr(M, "par", None),
                                     val=(mu_v, var_v), test=(mu_t, var_t), innov=inn)
    return out


def run_filters(patients, n_jobs=1, **kw):
    """Per-patient (personalised) filters; set n_jobs>1 to parallelise over patients."""
    if n_jobs == 1:
        return [filters_for_patient(p, **kw) for p in patients]
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    with ProcessPoolExecutor(n_jobs) as ex:
        return list(ex.map(partial(filters_for_patient, **kw), patients))


# =============================================================================
# 4. Neural networks (PyTorch)
# =============================================================================
def make_scaler(df_train):
    return dict(ins=float(np.std(df_train["ins_eff"]) + 1e-6),
                carb=float(np.std(df_train["carb_eff"]) + 1e-6))


def dnn_windows(df, origins, scaler, L=12, horizons=HORIZONS, future=True):
    """
    (n, L[+Hm], 6) sequences. Channels: cgm_n, is_future, ins_eff_n, carb_eff_n, sin(tod), cos(tod).
    With future=True the DNN also sees the *logged future inputs* (same information the filters get).
    """
    Hm = max(horizons)
    tod = (df.index.hour * 60 + df.index.minute).values / 1440.0 * 2 * np.pi
    feat = np.stack([np.nan_to_num((df["cgm"].values - 140.0) / 50.0), np.zeros(len(df)),
                     df["ins_eff"].values / scaler["ins"], df["carb_eff"].values / scaler["carb"],
                     np.sin(tod), np.cos(tod)], 1).astype(np.float32)
    rel = np.arange(-L + 1, (Hm + 1) if future else 1)
    X = feat[origins[:, None] + rel[None, :]]
    if future:
        X[:, L:, 0] = 0.0
        X[:, L:, 1] = 1.0
    return X


def _torch():
    import torch
    return torch


def _make_net(d_in, n_out, hidden, p_drop, L_past):
    torch = _torch(); nn = torch.nn

    class HeteroLSTM(nn.Module):
        """Mean + log-variance head; mean is a residual on the last observed CGM."""
        def __init__(self):
            super().__init__()
            self.rnn = nn.LSTM(d_in, hidden, batch_first=True)
            self.drop = nn.Dropout(p_drop)
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(p_drop),
                                      nn.Linear(hidden, 2 * n_out))

        def forward(self, x):
            h, _ = self.rnn(x)
            out = self.head(self.drop(h[:, -1]))
            mu, logv = out.chunk(2, -1)
            return x[:, L_past - 1, 0:1] + mu, logv.clamp(-7, 5)
    return HeteroLSTM()


def train_net(Xtr, Ytr, Xva, Yva, L_past=12, hidden=64, p_drop=0.1, epochs=20, lr=2e-3,
              bs=256, patience=4, seed=0, verbose=False):
    """Heteroscedastic Gaussian NLL, early stopping on validation NLL. Y in mg/dL."""
    torch = _torch()
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = _make_net(Xtr.shape[-1], Ytr.shape[1], hidden, p_drop, L_past).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    f = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)
    xtr, ytr = f(Xtr), f((Ytr - 140.0) / 50.0)
    xva, yva = f(Xva), f((Yva - 140.0) / 50.0)
    nll = lambda mu, lv, y: (0.5 * (lv + (y - mu) ** 2 / lv.exp())).mean()
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xtr), device=dev)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            mu, lv = net(xtr[b])
            loss = nll(mu, lv, ytr[b])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            v = nll(*net(xva), yva).item()
        if verbose:
            print(f"    ep {ep:02d} val NLL {v:.4f}")
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net


def predict_net(net, X, mc=0, bs=2048):
    """
    Returns mu, var (mg/dL), plus epistemic / aleatoric parts of the variance.
    mc=0 : deterministic pass (aleatoric only).  mc>0: MC dropout with `mc` stochastic passes.
    """
    torch = _torch()
    dev = next(net.parameters()).device
    net.train() if mc else net.eval()
    passes = max(mc, 1)
    mus, vars_ = [], []
    with torch.no_grad():
        for _ in range(passes):
            m_, v_ = [], []
            for i in range(0, len(X), bs):
                mu, lv = net(torch.as_tensor(X[i:i + bs], dtype=torch.float32, device=dev))
                m_.append(mu.cpu().numpy()); v_.append(lv.exp().cpu().numpy())
            mus.append(np.concatenate(m_) * 50 + 140); vars_.append(np.concatenate(v_) * 2500)
    net.eval()
    return combine(np.stack(mus), np.stack(vars_))


def combine(mus, vars_):
    """Mixture of Gaussians moments: mean of means; var = E[sigma^2] + Var[mu]."""
    mu = mus.mean(0)
    ale = vars_.mean(0)
    epi = mus.var(0)
    return mu, ale + epi, epi, ale


def ensemble_predict(nets, X, mc=0):
    outs = [predict_net(n, X, mc) for n in nets]
    # each net's own (mu, var) is one mixture component
    return combine(np.stack([o[0] for o in outs]), np.stack([o[1] for o in outs]))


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


# =============================================================================
# 6. Synthetic OhioT1DM-format data (smoke tests only; NOT a substitute for real data)
# =============================================================================
def simulate_ohio_like(out_dir, n_patients=3, days_train=14, days_test=6, seed=0):
    """
    Writes {pid}-ws-training.xml / -testing.xml with the OhioT1DM schema, generated from a
    Bergman-type simulator with unannounced carb error, sensor bias and CGM gaps.
    NOTE: this is close to the EKF's own model, so EKF results here are optimistic by construction.
    """
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    fmt = lambda t: t.strftime(TSF)
    for k in range(n_patients):
        rng = np.random.default_rng(seed + k)
        pid = str(900 + k)
        days = days_train + days_test
        n = days * 1440
        p1, p2, p3 = 0.006, 0.02, rng.uniform(1.2, 1.8) * 1e-4
        ti, tm, c, Gb = 55.0, 40.0, 5.5, rng.uniform(110, 140)
        basal, icr = rng.uniform(0.6, 1.0), rng.uniform(8, 12)
        t0 = pd.Timestamp("2027-01-01 00:00:00")
        u_ins, u_carb = np.zeros(n), np.zeros(n)
        meals, boluses = [], []
        for d in range(days):
            for mh, lo, hi in [(7.5, 30, 60), (12.5, 40, 80), (19.0, 40, 90), (16.0, 10, 25)]:
                if mh == 16.0 and rng.random() < 0.5:
                    continue
                m = int(d * 1440 + (mh + rng.normal(0, 0.6)) * 60)
                if not 0 < m < n - 400:
                    continue
                announced = rng.uniform(lo, hi)
                actual = announced * rng.uniform(0.7, 1.3)
                dose = round(announced / icr * rng.uniform(0.8, 1.15), 1)
                u_carb[m] += actual; u_ins[m] += dose
                meals.append((t0 + pd.Timedelta(minutes=m), announced))
                boluses.append((t0 + pd.Timedelta(minutes=m), dose))
        G, X, Isc, Ip, D1, D2 = Gb, 0.0, 0.0, 0.0, 0.0, 0.0
        b = 0.0
        cgm = np.full(n // DT, np.nan)
        for m in range(n):
            dG = -p1 * (G - Gb) - X * G + c * D2 / tm
            dX = -p2 * X + p3 * Ip
            dIsc = -Isc / ti + u_ins[m]; dIp = (Isc - Ip) / ti
            dD1 = -D1 / tm + u_carb[m]; dD2 = (D1 - D2) / tm
            G = float(np.clip(G + dG + rng.normal(0, 0.25), 40, 400))
            X += dX; Isc += dIsc; Ip += dIp; D1 += dD1; D2 += dD2
            b = 0.995 * b + rng.normal(0, 0.25)
            if m % DT == 0:
                cgm[m // DT] = G + b + rng.normal(0, 3.0)
        gaps = rng.integers(0, len(cgm) - 60, 8)
        for g in gaps:
            cgm[g:g + rng.integers(3, 40)] = np.nan
        for part, (a, z_) in {"training": (0, days_train * 288), "testing": (days_train * 288, len(cgm))}.items():
            lines = [f'<patient id="{pid}" weight="80" insulin_type="Humalog">', "<glucose_level>"]
            for i in range(a, z_):
                if not np.isnan(cgm[i]):
                    lines.append(f'<event ts="{fmt(t0 + pd.Timedelta(minutes=DT * i))}" value="{int(round(cgm[i]))}"/>')
            lines += ["</glucose_level>", "<basal>",
                      f'<event ts="{fmt(t0 + pd.Timedelta(minutes=DT * a))}" value="{basal:.2f}"/>',
                      "</basal>", "<temp_basal>", "</temp_basal>", "<bolus>"]
            for ts, dose in boluses:
                if t0 + pd.Timedelta(minutes=DT * a) <= ts < t0 + pd.Timedelta(minutes=DT * z_):
                    lines.append(f'<event ts_begin="{fmt(ts)}" ts_end="{fmt(ts)}" type="normal" dose="{dose}"/>')
            lines += ["</bolus>", "<meal>"]
            for ts, cb in meals:
                if t0 + pd.Timedelta(minutes=DT * a) <= ts < t0 + pd.Timedelta(minutes=DT * z_):
                    lines.append(f'<event ts="{fmt(ts)}" type="Lunch" carbs="{cb:.0f}"/>')
            lines += ["</meal>", "</patient>"]
            (out / f"{pid}-ws-{part}.xml").write_text("\n".join(lines))
    return out
