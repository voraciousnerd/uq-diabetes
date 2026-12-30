# E20 blind check: HUPA-UCM loader and audits

Data is **not** in the repository (`data/` is git-ignored). Extract `HUPA_UCM.zip` into `data/hupa_ucm/`; the loader
reads `data/hupa_ucm/HUPA-UCM Diabetes Dataset/Preprocessed`.

| File | Purpose |
|---|---|
| `audit_interp.py` | Establishes that the published 5-minute glucose is linear interpolation of a 15-minute series, and which rows are the real readings |
| `hupa.py` | Loader: HUPA-UCM -> the same per-patient grid as `uqgluc/data.py`. Run it directly to audit its own output |
| `test_no_leakage.py` | Rebuilds every sampled input window using only data at or before the origin and compares. Must print `NO LEAKAGE` |

Findings and the design decisions they force: `runs/E20_blind_hupaucm/AUDIT.md`, addendum 2026-12-30.

**The pre-registration is not written yet, and no model has been run on this data set.** That order is deliberate: the
definition and pass marks must be frozen before the first run, or the blind property that makes E20 worth doing is
gone. Nothing in this directory fits or evaluates a model.
