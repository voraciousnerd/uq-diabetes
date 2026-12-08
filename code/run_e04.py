"""E04 — conformal calibration variants on the E01 predictions (evaluation only; RQ4, decisions D19/D33).
Variants per model & horizon:
  native            : the model's own central intervals
  CP-pooled         : split CP, scores of all patients' val split (E01 default)
  CP-patient        : split CP, scores of the SAME patient's val split (personalised calibration)
  ACI-g{0.001,0.005,0.02}: adaptive conformal, pooled calibration scores, delayed feedback
Reported: marginal PICP/MPIW/IS at 80/95 %, coverage across patients (min, sd) and in hypoglycaemia (<70 mg/dL).
Usage: python run_e04.py <data_dir> <E01_run_dir> <out_run_dir>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.evaluate as E, uqgluc.assemble as A

DATA, SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); (OUT / "figures").mkdir(parents=True, exist_ok=True)
S = A.load(DATA, SRC); idx, Y, mix = S["idx"], S["Y"], S["mix"]
HZ = list(D.HORIZONS); pv, pt, ot = idx["val_pid"], idx["test_pid"], idx["test_origin"]
rows = []
for n in S["models"]:
    for j, h in enumerate(HZ):
        sl = lambda a: a[:, j] if a.ndim == 2 else a[:, j, :]
        (wv, mv, sv), (wt, mt, st) = (tuple(sl(a) for a in mix[(n, s)]) for s in ("val", "test"))
        yv, yt = Y["val"][:, j], Y["test"][:, j]
        m_v, v_v = E.moments(wv, mv, sv); m_t, v_t = E.moments(wt, mt, st); s_v, s_t = np.sqrt(v_v), np.sqrt(v_t)
        cal = np.abs(yv - m_v) / s_v
        for lev in (0.80, 0.95):
            a = 1 - lev; V = {}
            V["native"] = (E.quantile(wt, mt, st, a / 2), E.quantile(wt, mt, st, 1 - a / 2))
            V["CP-pooled"] = E.split_conformal(yv, m_v, s_v, m_t, s_t, lev)[:2]
            l = np.empty(len(yt)); u = np.empty(len(yt))
            for pid in np.unique(pt):
                mt_, mv_ = pt == pid, pv == pid
                l[mt_], u[mt_], _ = E.split_conformal(yv[mv_], m_v[mv_], s_v[mv_], m_t[mt_], s_t[mt_], lev)
            V["CP-patient"] = (l, u)
            for g in (0.001, 0.005, 0.02):
                l = np.empty(len(yt)); u = np.empty(len(yt))
                for pid in np.unique(pt):
                    m_ = pt == pid
                    l[m_], u[m_] = E.aci(yt[m_], m_t[m_], s_t[m_], ot[m_], h, cal, lev, gamma=g)
                V[f"ACI-g{g}"] = (l, u)
            for vname, (l, u) in V.items():
                cov = (yt >= l) & (yt <= u)
                per_p = pd.Series(cov).groupby(pt).mean()
                rows.append(dict(model=n, horizon_min=h * D.DT, level=lev, variant=vname, PICP=cov.mean(), MPIW=np.mean(u - l),
                                 IS=np.mean(E.interval_score(yt, l, u, a)), PICP_patient_min=per_p.min(), PICP_patient_sd=per_p.std(),
                                 PICP_hypo70=cov[yt < 70].mean(), n_hypo=int((yt < 70).sum())))
    print("done", n, flush=True)
res = pd.DataFrame(rows); res.to_csv(OUT / "04_conformal.csv", index=False)
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, hm in zip(axs, (30, 60)):
    g = res[(res.horizon_min == hm) & (res.level == 0.95)].pivot(index="model", columns="variant", values="PICP_hypo70")
    g.plot.bar(ax=ax, width=.85); ax.axhline(.95, c="k", ls="--", lw=1); ax.set(title=f"95% coverage when glucose < 70 mg/dL, {hm} min", ylim=(0, 1.02))
    ax.legend(fontsize=6)
plt.tight_layout(); plt.savefig(OUT / "figures/04_hypo_coverage.png", dpi=130); plt.close()
print("DONE")

