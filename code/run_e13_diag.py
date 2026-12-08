"""E13 post-hoc check (added after seeing the E13 result): share of impossible 60-min forecast means of each fitted twin.
Usage: python run_e13_diag.py <ohio_dir> <e13_dir>
  Writes 13_divergence.csv (aggregates only). "Impossible" = mean below 0, above 700 mg/dL, or not finite."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import uqgluc.data as D, uqgluc.twin as T
import run_e13 as R13

ohio, OUT = sys.argv[1], Path(sys.argv[2])
H = max(D.HORIZONS)
rows = []
for p in D.load_all(ohio):
    s = json.loads((OUT / "twin" / f"{p.pid}.json").read_text())
    zs, ui, uc, bd = R13.simulate(p, np.array(s["theta_true"]), s["seed"])
    x0, P0 = T.init_state(zs)
    for w, key in (("true", "theta_true"), ("v3", "theta_v3"), ("cont", "theta")):
        th, Q, R = T.unpack(np.array(s[key]))
        for split in ("fit", "val", "test"):
            o = D.origins(p, split, 1)
            o = o[o < len(zs) - H]
            m = T.run_filter(0, zs, ui, uc, bd, th, Q, R, x0, P0, o, H, False, False)[1][:, H - 1]
            bad = ~np.isfinite(m) | (m < 0) | (m > 700)
            rows.append(dict(pid=p.pid, params=w, split=split, n=len(o), share_impossible=float(bad.mean())))
res = pd.DataFrame(rows)
res.to_csv(OUT / "13_divergence.csv", index=False)
print(res[res.share_impossible > 0].to_string(index=False))
print("DIAG DONE")

