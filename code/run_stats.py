"""E22: significance tests and CIs for E18's 12-patient run and E21 (D75).

Adds the patient-level bootstrap CIs and paired Wilcoxon tests that E18_full_RBG and E21 were missing, using the
same helpers and the same Holm formulation as E11/E14 (uqgluc.evaluate, D22). Refits nothing: it reads the
per-patient CSVs the runs already produced.

The test family is frozen in runs/E22_statistics/DEFINITION.md. Primary = validation, because E18's definition
decides on validation CRPS; test is a secondary block with its own Holm correction. E21 gets CIs only - with four
patients the smallest reachable two-sided Wilcoxon p is 0.125, so no test there can be significant.

  python -I code/run_stats.py --e18 runs/E18_full_RBG --e12 runs/E12_twin_convergence \
      --e21 runs/E21_sensor_noise_prior --out runs/E22_statistics
"""
import argparse as ap
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uqgluc import evaluate as E  # noqa: E402

P = ap.ArgumentParser()
P.add_argument("--e18", required=True)
P.add_argument("--e12", required=True)
P.add_argument("--e21", required=True)
P.add_argument("--out", required=True)
P.add_argument("--boot", type=int, default=10000)

REFS = ["EKF-new", "DeepEnsemble"]        # the two references of E18 Q1 and Q2
HORIZONS = [30, 60]


def holm(block, key="p"):
    """Holm 1979 step-down, written exactly as run_e11.py writes it."""
    p = np.array([r[key] for r in block], float)
    run = 0.0
    for i, j in enumerate(np.argsort(p)):
        run = max(run, (len(p) - i) * p[j])
        block[j]["p_holm"] = min(run, 1.0)
    return block


def wilcoxon_floor(n):
    """Smallest two-sided p the signed-rank test can return at this n (all pairs one way)."""
    if n < 1:
        return 1.0
    a = np.arange(1.0, n + 1.0)
    return float(wilcoxon(a, a + 1.0).pvalue)


def perm_p(d):
    """Exact two-sided sign-flip permutation test on the mean paired difference (D45 method, 2^n assignments).

    An independent check on paired_wilcoxon: different statistic, different assumptions. Only used up to n = 20.
    """
    d = np.asarray(d, float)
    if len(d) > 20:
        return float("nan")
    obs = abs(d.mean())
    hits = sum(1 for s in itertools.product([1, -1], repeat=len(d)) if abs((d * np.array(s)).mean()) >= obs - 1e-12)
    return hits / 2 ** len(d)


def paired(df, split, horizon, arm_col, a, b):
    """Per-patient CRPS for two models on identical origins, aligned by pid."""
    q = df[(df["split"] == split) & (df["horizon_min"] == horizon)]
    xa = q[q[arm_col] == a].set_index("pid")["CRPS"].sort_index()
    xb = q[q[arm_col] == b].set_index("pid")["CRPS"].sort_index()
    common = xa.index.intersection(xb.index)
    return xa.loc[common], xb.loc[common]


def main(A):
    out = Path(A.out)
    out.mkdir(parents=True, exist_ok=True)

    rbg = pd.read_csv(Path(A.e18) / "18_RBG_per_patient.csv")
    base = pd.read_csv(Path(A.e12) / "12_per_patient.csv")
    both = pd.concat([rbg[["pid", "split", "model", "horizon_min", "CRPS"]],
                      base[["pid", "split", "model", "horizon_min", "CRPS"]]], ignore_index=True)

    # ---------------------------------------------------------------- E18: primary (val) and secondary (test)
    blocks = {}
    for label, split in (("primary", "val"), ("secondary", "test")):
        block = []
        for ref in REFS:
            for h in HORIZONS:
                a, b = paired(both, split, h, "model", "EKF-RBG", ref)
                assert len(a) == 12, f"expected 12 paired patients, got {len(a)} for {split} {h} {ref}"
                d = (a - b).values
                mean, lo, hi = E.bootstrap_mean_ci(d, B=A.boot, seed=0)
                block.append(dict(family=label, split=split, horizon_min=h, comparison=f"EKF-RBG vs {ref}", n=len(a),
                                  median_RBG=float(a.median()), median_ref=float(b.median()),
                                  median_diff=float(np.median(d)), mean_diff=float(mean),
                                  ci_lo=float(lo), ci_hi=float(hi), rbg_better_in=int((a < b).sum()),
                                  median_pct=float(100 * np.median((a.values - b.values) / b.values)),
                                  p=E.paired_wilcoxon(a.values, b.values), p_perm_check=perm_p(d)))
        blocks[label] = pd.DataFrame(holm(block))

    e18 = pd.concat([blocks["primary"], blocks["secondary"]], ignore_index=True)
    e18.to_csv(out / "22_e18_tests.csv", index=False)

    # ---------------------------------------------------------------- E21: CIs only, no p-value (n = 4)
    fixed = pd.read_csv(Path(A.e21) / "18_RBG_per_patient.csv")
    rows = []
    for split in ("val", "test"):
        for h in HORIZONS:
            f = fixed[(fixed.split == split) & (fixed.horizon_min == h) & (fixed.model == "EKF-RBG")]
            g = rbg[(rbg.split == split) & (rbg.horizon_min == h) & (rbg.model == "EKF-RBG")]
            f, g = f.set_index("pid")["CRPS"].sort_index(), g.set_index("pid")["CRPS"].sort_index()
            common = f.index.intersection(g.index)
            f, g = f.loc[common], g.loc[common]
            d = (f - g).values
            mean, lo, hi = E.bootstrap_mean_ci(d, B=A.boot, seed=0)
            rows.append(dict(split=split, horizon_min=h, n=len(d), comparison="R fixed 225 minus R free",
                             median_fixed=float(f.median()), median_free=float(g.median()),
                             median_diff=float(np.median(d)), mean_diff=float(mean), ci_lo=float(lo), ci_hi=float(hi),
                             worse_in=int((f > g).sum()), median_pct=float(100 * np.median((f.values - g.values) / g.values)),
                             p="not computed (n=4; floor %.3f)" % wilcoxon_floor(len(d))))
    e21 = pd.DataFrame(rows)
    e21.to_csv(out / "22_e21_paired_ci.csv", index=False)

    floors = pd.DataFrame([dict(n=n, min_two_sided_wilcoxon_p=wilcoxon_floor(n),
                                min_after_holm_over_4=min(4 * wilcoxon_floor(n), 1.0)) for n in (3, 4, 5, 12)])
    floors.to_csv(out / "22_power_floor.csv", index=False)

    pd.set_option("display.width", 200)
    print("=== E18, 12 patients: PRIMARY family (validation CRPS), Holm over 4 ===")
    cols = ["horizon_min", "comparison", "n", "median_RBG", "median_ref", "median_diff", "median_pct",
            "ci_lo", "ci_hi", "rbg_better_in", "p", "p_holm", "p_perm_check"]
    print(blocks["primary"][cols].round(4).to_string(index=False))
    print("\n=== E18: SECONDARY family (test CRPS), Holm over its own 4 ===")
    print(blocks["secondary"][cols].round(4).to_string(index=False))
    print("\n=== E21, 4 patients: description only, NO p-value ===")
    print(e21[["split", "horizon_min", "n", "median_fixed", "median_free", "median_diff", "median_pct",
               "ci_lo", "ci_hi", "worse_in", "p"]].round(4).to_string(index=False))
    print("\np_perm_check is an independent exact sign-flip permutation test (D45); it is NOT Holm-corrected and is")
    print("reported only to confirm the Wilcoxon p is not an artefact of its own assumptions.")
    print("\n=== smallest reachable two-sided Wilcoxon p by sample size ===")
    print(floors.round(6).to_string(index=False))
    print("\nDONE")


if __name__ == "__main__":
    main(P.parse_args())
