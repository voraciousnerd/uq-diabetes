"""Metrics on Gaussian-mixture predictive distributions, conformal wrappers, clinical error grid, statistics.
Decisions D19-D22, D32-D34.
Per-sample quantities (mean, variance, NLL, CRPS, PIT, native interval bounds) are computed ONCE per model/horizon
(`per_sample`) and then aggregated over any subset (`aggregate`): identical numbers, far less compute."""
from __future__ import annotations
import numpy as np
from scipy.stats import norm, wilcoxon

LEVELS = (0.50, 0.80, 0.95)
STRATA = {"<54": (0, 54), "54-70": (54, 70), "70-180": (70, 180.0001), "180-250": (180.0001, 250), ">250": (250, 1e9)}  # D10
GRID = np.linspace(0.05, 0.95, 19)


# ----------------------------------------------------------------------------- mixture utilities
def moments(w, mu, sd):
    m = (w * mu).sum(-1)
    v = (w * (sd ** 2 + mu ** 2)).sum(-1) - m ** 2
    return m, np.maximum(v, 1e-9)


def cdf(w, mu, sd, y):
    return (w * norm.cdf((y[..., None] - mu) / sd)).sum(-1)


def nll(w, mu, sd, y):
    lp = np.log(np.maximum(w, 1e-300)) + norm.logpdf(y[..., None], mu, sd)
    mx = lp.max(-1, keepdims=True)
    return -(mx[..., 0] + np.log(np.exp(lp - mx).sum(-1)))


def _A(m, s):
    return 2 * s * norm.pdf(m / s) + m * (2 * norm.cdf(m / s) - 1)


def crps(w, mu, sd, y):
    """Closed-form CRPS of a Gaussian mixture (Grimit et al., QJRMS 2006); chunked so that K^2 temporaries stay < ~2e7."""
    K = w.shape[-1]; chunk = max(1, int(2e7 // (K * K)))
    out = np.empty(y.shape)
    for i in range(0, len(y), chunk):
        W, Mu, S, Y = w[i:i + chunk], mu[i:i + chunk], sd[i:i + chunk], y[i:i + chunk]
        t1 = (W * _A(Y[..., None] - Mu, S)).sum(-1)
        if K == 1:
            t2 = 0.5 * _A(np.zeros_like(S[..., 0]), np.sqrt(2) * S[..., 0])
        else:
            dm = Mu[..., :, None] - Mu[..., None, :]; ss = np.sqrt(S[..., :, None] ** 2 + S[..., None, :] ** 2)
            t2 = 0.5 * (W[..., :, None] * W[..., None, :] * _A(dm, ss)).sum((-1, -2))
        out[i:i + chunk] = t1 - t2
    return out


def quantile(w, mu, sd, p, iters=60):
    lo = (mu - 10 * sd).min(-1); hi = (mu + 10 * sd).max(-1)
    for _ in range(iters):
        mid = 0.5 * (lo + hi); c = cdf(w, mu, sd, mid) < p
        lo = np.where(c, mid, lo); hi = np.where(c, hi, mid)
    return 0.5 * (lo + hi)


def interval_score(y, l, u, alpha):
    """Gneiting & Raftery 2007, eq. 43 (strictly proper for central (1-alpha) intervals)."""
    return (u - l) + 2 / alpha * (l - y) * (y < l) + 2 / alpha * (y - u) * (y > u)


# ----------------------------------------------------------------------------- Clarke error grid (Clarke et al. 1987)
def clarke_zones(ref, pred):
    """Zone boundaries as in Clarke et al., Diabetes Care 1987;10:622 (common reference implementation)."""
    z = np.full(len(ref), "B", dtype=object)
    A = ((ref <= 70) & (pred <= 70)) | ((pred <= 1.2 * ref) & (pred >= 0.8 * ref))
    E = ((ref >= 180) & (pred <= 70)) | ((ref <= 70) & (pred >= 180))
    C = (((ref >= 70) & (ref <= 290)) & (pred >= ref + 110)) | (((ref >= 130) & (ref <= 180)) & (pred <= 7 / 5 * ref - 182))
    Dz = ((ref >= 240) & (pred >= 70) & (pred <= 180)) | ((ref <= 175 / 3) & (pred <= 180) & (pred >= 70)) | \
         ((ref >= 175 / 3) & (ref <= 70) & (pred >= 6 / 5 * ref))
    z[Dz] = "D"; z[C] = "C"; z[E] = "E"; z[A] = "A"
    return z


# ----------------------------------------------------------------------------- per-sample computation + aggregation
def per_sample(y, w, mu, sd):
    m, v = moments(w, mu, sd)
    ps = dict(y=y, m=m, sd=np.sqrt(v), nll=nll(w, mu, sd, y), crps=crps(w, mu, sd, y), pit=cdf(w, mu, sd, y),
              zone=clarke_zones(y, m))
    for lev in LEVELS:
        a = 1 - lev
        ps[("int", lev)] = (quantile(w, mu, sd, a / 2), quantile(w, mu, sd, 1 - a / 2))
    return ps


def aggregate(ps, mask=None, intervals=None):
    """Metrics over the samples selected by `mask`; `intervals` {level: (l,u)} overrides the native intervals."""
    s = slice(None) if mask is None else mask
    y, m, pit, z = ps["y"][s], ps["m"][s], ps["pit"][s], ps["zone"][s]
    emp = np.array([(pit <= g).mean() for g in GRID])
    out = dict(n=int(len(y)), RMSE=np.sqrt(np.mean((y - m) ** 2)), MAE=np.mean(np.abs(y - m)), MARD=100 * np.mean(np.abs(y - m) / y),
               NLL=ps["nll"][s].mean(), CRPS=ps["crps"][s].mean(),
               CalErr_Kuleshov=float(((GRID - emp) ** 2).sum()), CalErr_MAE=float(np.abs(GRID - emp).mean()),
               mean_sd=ps["sd"][s].mean(), EGA_A=100 * np.mean(z == "A"), EGA_AB=100 * np.mean((z == "A") | (z == "B")),
               EGA_DE=100 * np.mean((z == "D") | (z == "E")))
    for lev in LEVELS:
        l, u = intervals[lev] if intervals else ps[("int", lev)]
        l, u = l[s], u[s]; k = int(lev * 100)
        out[f"PICP{k}"] = np.mean((y >= l) & (y <= u)); out[f"MPIW{k}"] = np.mean(u - l)
        out[f"IS{k}"] = np.mean(interval_score(y, l, u, 1 - lev))
    return out


# ----------------------------------------------------------------------------- conformal (D19)
def _q_higher(sorted_scores, level):
    """Empirical quantile with the conservative 'higher' rule on pre-sorted scores (O(1))."""
    n = len(sorted_scores); k = int(np.clip(np.ceil(level * n) - 1, 0, n - 1))
    return sorted_scores[k]


def split_conformal(y_cal, m_cal, s_cal, m, s, level):
    """Normalised split conformal (Lei et al. 2018): score |y-m|/s, finite-sample level ceil((n+1)(1-a))/n."""
    sc = np.sort(np.abs(y_cal - m_cal) / s_cal); n = len(sc)
    q = _q_higher(sc, min(1.0, np.ceil((n + 1) * level) / n))
    return m - q * s, m + q * s, q


def aci(y, m, s, t_origin, h, cal_scores, level, gamma=0.005):
    """Adaptive conformal inference (Gibbs & Candes 2021), online in time order for ONE patient & horizon.
    Feedback delay: the miss of the forecast made at origin t is used only once t+h has been observed.
    alpha_t is clipped to [1e-3, 0.999] (alpha<=0 would mean an infinite interval)."""
    sc = np.sort(cal_scores); target = 1 - level; a = target
    order = np.argsort(t_origin); l = np.empty(len(y)); u = np.empty(len(y))
    pending = []                                  # (time the target becomes known, miss), kept in time order
    for i in order:
        t = t_origin[i]
        while pending and pending[0][0] <= t:
            _, miss = pending.pop(0); a = a + gamma * (target - miss)
        q = _q_higher(sc, 1 - min(max(a, 1e-3), 0.999))
        l[i], u[i] = m[i] - q * s[i], m[i] + q * s[i]
        pending.append((t + h, float(not (l[i] <= y[i] <= u[i]))))
    return l, u


# ----------------------------------------------------------------------------- statistics (D22)
def bootstrap_mean_ci(vals, B=10000, seed=0):
    rng = np.random.default_rng(seed); v = np.asarray(vals, float)
    bs = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    return v.mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975)


def paired_wilcoxon(a, b):
    """Two-sided Wilcoxon signed-rank on per-patient values (Demsar 2006)."""
    a, b = np.asarray(a), np.asarray(b)
    return float(wilcoxon(a, b).pvalue) if np.any(a != b) else 1.0


# backward-compatible single call (used by older scripts)
def score(y, w, mu, sd, intervals=None):
    ps = per_sample(y, w, mu, sd)
    return aggregate(ps, None, intervals), ps["pit"]

