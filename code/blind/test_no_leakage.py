"""Empirical no-leakage test: for each origin, rebuild the input window using ONLY data at or before the origin and
compare with the window the loader produced. Any difference is future information entering the window."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path('.').resolve()))
sys.path.insert(0, str(Path('..').resolve()))
import uqgluc.data as D
from uqgluc.data import interp_short_gaps
import hupa

L = 36
ps = hupa.load_all(sys.argv[1])
worst = 0.0; checked = 0; bad_origins = 0
for p in ps:
    cgm = p.df.cgm.values
    full = p.df.cgm_in.values
    for split in ("fit", "val", "test"):
        o = D.origins(p, split, L)
        step = max(1, len(o) // 40)                     # sample for speed
        for t in o[::step]:
            causal = interp_short_gaps(cgm[: t + 1])    # nothing after the origin is visible
            a, b = t - L + 1, t + 1
            w_causal, w_full = causal[a:b], full[a:b]
            checked += 1
            if np.any(np.isnan(w_causal) != np.isnan(w_full)):
                bad_origins += 1; continue
            m = ~np.isnan(w_full)
            if m.any():
                d = float(np.max(np.abs(w_causal[m] - w_full[m])))
                if d > worst: worst = d
                if d > 1e-9: bad_origins += 1
print(f"origins checked: {checked}")
print(f"windows differing from the causal rebuild: {bad_origins}")
print(f"largest absolute difference: {worst:.3e} mg/dL")
print("NO LEAKAGE" if bad_origins == 0 and worst < 1e-9 else "LEAKAGE DETECTED")
