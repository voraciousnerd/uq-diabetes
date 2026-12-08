"""E08 step 1: count hypoglycaemia episodes per patient in validation and test, BEFORE looking at any model output.
Uses only the CGM data and the E01 forecast origins (dl/index.npz); no predictions are read. Decisions D40-D42.
Usage: python run_e08_counts.py <data_dir> <E01_run_dir> <out_dir>  ->  <out_dir>/08_episode_counts.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.events as EV

DATA, RUN, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
EV._selftest()
idx = np.load(RUN / "dl" / "index.npz", allow_pickle=True)
rows = []
for p in D.load_all(DATA):
    cgm = p.df.cgm.values.astype(float)
    for thr in (70.0, 54.0):
        onsets, ongoing = EV.episodes(cgm, thr)                     # on the continuous grid, split by onset afterwards
        for split in ("val", "test"):
            org = np.sort(idx[f"{split}_origin"][idx[f"{split}_pid"] == p.pid]).astype(int)
            assert len(org) and np.all(~np.isnan(cgm[org]))
            region = p.df.scored.values if split == "test" else (p.df.part.values == "val")
            on = onsets[region[onsets]]
            # eligibility is "current CGM >= 70 and no open <70 episode" for the 70 level, and likewise at 54
            el = EV.eligible(cgm, ongoing, org, thr)
            r = dict(pid=p.pid, split=split, threshold=int(thr), n_episodes=len(on), n_origins=len(org),
                     monitored_days=len(org) * D.DT / 1440, n_eligible=len(el))
            for h in D.HORIZONS:
                r[f"scorable_{h * D.DT}"] = int(EV.scorable(on, el, h).sum())
            rows.append(r)
res = pd.DataFrame(rows)
res.to_csv(OUT / "08_episode_counts.csv", index=False)
cols = ["n_episodes", "scorable_30", "scorable_60", "monitored_days"]
print(res.pivot_table(index="pid", columns=["threshold", "split"], values="n_episodes", aggfunc="sum").to_string())
print(res.groupby(["threshold", "split"])[cols].sum().round(1).to_string())
print("DONE")

