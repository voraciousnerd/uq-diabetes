"""E02 follow-up (RQ3): where does knowing the FUTURE inputs help? Splits the identical test origins into
  'meal in horizon'  : a carbohydrate entry occurs in (t, t+h]   (future meal unknown to the primary models, known in E02)
  'no meal'          : none
and compares E01 (past-only, D6) with E02 (logged future inputs) per model: RMSE, CRPS, mean predictive SD, 95% coverage.
Usage: python run_e02_subset.py <data_dir> <runs_root>  ->  <runs_root>/E02_future_inputs/02_meal_subset.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.evaluate as E, uqgluc.assemble as A

DATA, ROOT = Path(sys.argv[1]), Path(sys.argv[2])
S1, S2 = A.load(DATA, ROOT / "E01_baseline"), A.load(DATA, ROOT / "E02_future_inputs")
for k in ("test_pid", "test_origin"):
    assert np.array_equal(S1["idx"][k], S2["idx"][k]), f"origins differ: {k}"
P, pid, org = S1["P"], S1["idx"]["test_pid"], S1["idx"]["test_origin"]
rows = []
for j, h in enumerate(D.HORIZONS):
    meal = np.array([P[p].df.carbs.values[o + 1:o + h + 1].sum() > 0 for p, o in zip(pid, org)])
    for tag, mask in (("meal in horizon", meal), ("no meal", ~meal)):
        for run, S in (("E01 past-only", S1), ("E02 future inputs", S2)):
            y = S["Y"]["test"][:, j]
            for n in S["models"]:
                w, mu, sd = (a[:, j] if a.ndim == 2 else a[:, j, :] for a in S["mix"][(n, "test")])
                m, v = E.moments(w, mu, sd); lo, hi = E.quantile(w, mu, sd, .025), E.quantile(w, mu, sd, .975)
                cr = E.crps(w, mu, sd, y)
                rows.append(dict(horizon_min=h * D.DT, subset=tag, n=int(mask.sum()), run=run, model=n,
                                 RMSE=float(np.sqrt(((m - y)[mask] ** 2).mean())), CRPS=float(np.mean(cr[mask])),
                                 mean_sd=float(np.sqrt(v[mask]).mean()), PICP95=float(((y >= lo) & (y <= hi))[mask].mean())))
    print("done horizon", h * D.DT, flush=True)
df = pd.DataFrame(rows); df.to_csv(ROOT / "E02_future_inputs/02_meal_subset.csv", index=False)
piv = df.pivot_table(index=["horizon_min", "subset", "model"], columns="run", values=["RMSE", "CRPS", "mean_sd"])
print(piv.round(2).to_string()); print("DONE")

