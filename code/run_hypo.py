"""Hypoglycaemia analysis of a run (identical test origins as run_eval):
 (1) per-patient counts of hypo targets and per-patient 95% coverage / RMSE among targets < 70 mg/dL (level 1+2, Battelino 2019);
 (2) hypo-risk forecasting: p = P(G_{t+h} < 70) from each predictive distribution, scored against the event y < 70 with the
     Brier score (strictly proper, Gneiting & Raftery 2007), AUROC, and sensitivity / false-alarm rate at p >= 0.5;
 (3) patient-level bootstrap CIs (D22) for the pooled hypo coverage and Brier score.
Usage: python run_hypo.py <data_dir> <run_dir> [twin_names] [dl_dir]
  ->  <run_dir>/06h_hypo_per_patient.csv, 06h_hypo_summary.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.evaluate as E, uqgluc.assemble as A

DATA, RUN = Path(sys.argv[1]), Path(sys.argv[2])
TWIN_NAMES = sys.argv[3].split(",") if len(sys.argv) > 3 else ["EKF", "UKF"]
DL_DIR = Path(sys.argv[4]) if len(sys.argv) > 4 else None
S = A.load(DATA, RUN, None, TWIN_NAMES, DL_DIR); idx, Y, mix, MODELS = S["idx"], S["Y"], S["mix"], S["models"]
pid = idx["test_pid"]; HZ = list(D.HORIZONS); THR = 70.0
PTS = np.unique(pid); PIDX = {q: np.flatnonzero(pid == q) for q in PTS}
rng = np.random.default_rng(0); BOOT = [rng.choice(PTS, len(PTS), replace=True) for _ in range(2000)]   # same resamples for every model
rows, summ = [], []
for n in MODELS:
    for j, h in enumerate(HZ):
        w, mu, sd = (a[:, j] if a.ndim == 2 else a[:, j, :] for a in mix[(n, "test")])
        y = Y["test"][:, j]
        lo, hi = E.quantile(w, mu, sd, .025), E.quantile(w, mu, sd, .975)
        m, _ = E.moments(w, mu, sd)
        p = E.cdf(w, mu, sd, np.full_like(y, THR)); ev = (y < THR).astype(float)
        cov = (y >= lo) & (y <= hi)
        for q in PTS:
            k = pid == q; kh = k & (y < THR)
            rows.append(dict(model=n, horizon_min=h * D.DT, pid=q, n=int(k.sum()), n_lt54=int((k & (y < 54)).sum()), n_lt70=int(kh.sum()),
                             PICP95_lt70=float(cov[kh].mean()) if kh.sum() else np.nan,
                             RMSE_lt70=float(np.sqrt(((m[kh] - y[kh]) ** 2).mean())) if kh.sum() else np.nan,
                             MPIW95_lt70=float((hi - lo)[kh].mean()) if kh.sum() else np.nan,
                             Brier=float(((p[k] - ev[k]) ** 2).mean()),
                             AUROC=float(roc_auc_score(ev[k], p[k])) if 0 < ev[k].sum() < k.sum() else np.nan))
        hyp = y < THR; alarm = p >= 0.5
        bs_cov, bs_bri = [], []                                  # patient-level bootstrap of the pooled statistics (D22)
        for b in BOOT:
            sel = np.concatenate([PIDX[q] for q in b]); hh = hyp[sel]
            bs_cov.append(cov[sel][hh].mean() if hh.sum() else np.nan); bs_bri.append(((p[sel] - ev[sel]) ** 2).mean())
        summ.append(dict(model=n, horizon_min=h * D.DT, n_lt70=int(hyp.sum()), n_patients_with_hypo=int(len(np.unique(pid[hyp]))),
                         PICP95_lt70=float(cov[hyp].mean()), PICP95_lt70_lo=float(np.nanpercentile(bs_cov, 2.5)), PICP95_lt70_hi=float(np.nanpercentile(bs_cov, 97.5)),
                         RMSE_lt70=float(np.sqrt(((m[hyp] - y[hyp]) ** 2).mean())),
                         Brier=float(((p - ev) ** 2).mean()), Brier_lo=float(np.percentile(bs_bri, 2.5)), Brier_hi=float(np.percentile(bs_bri, 97.5)),
                         AUROC=float(roc_auc_score(ev, p)), sens_at_p50=float(alarm[hyp].mean()),
                         false_alarm_rate_at_p50=float(alarm[~hyp].mean()), PPV_at_p50=float(hyp[alarm].mean()) if alarm.sum() else np.nan))
    print("done", n, flush=True)
pd.DataFrame(rows).to_csv(RUN / "06h_hypo_per_patient.csv", index=False)
pd.DataFrame(summ).to_csv(RUN / "06h_hypo_summary.csv", index=False)
print("DONE")

