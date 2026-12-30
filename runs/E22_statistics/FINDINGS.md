# E22 findings: the 12-patient comparison, tested

Run 2026-12-30. Definition frozen before any test was computed: `DEFINITION.md` (D75). Command:

```
python -I code/run_stats.py --e18 runs/E18_full_RBG --e12 runs/E12_twin_convergence \
    --e21 runs/E21_sensor_noise_prior --out runs/E22_statistics
```

Nothing was refitted. Full console output in `stats.log`.

**Post hoc, not pre-registered.** E18's definition declared a pass mark but no significance-test family, and the per-patient win
counts were seen before the family in `DEFINITION.md` was written. These are post hoc tests of comparisons that E18's own
Questions 1 and 2 had already fixed. They must be described that way wherever they appear. Not blind: E01-E21 were seen.

## Primary family: validation CRPS, 12 patients, Holm over the four

| horizon | comparison | median RBG | median ref | median diff | median % | 95 % CI of mean diff | RBG better in | p | **p Holm** |
|---|---|---|---|---|---|---|---|---|---|
| 30 | EKF-RBG vs EKF-new | 11.220 | 11.798 | −0.316 | −2.73 % | [−0.814, −0.227] | 10/12 | 0.0034 | **0.0068** |
| 60 | EKF-RBG vs EKF-new | 19.505 | 20.974 | −1.312 | −6.28 % | [−1.904, −0.640] | 10/12 | 0.0049 | **0.0068** |
| 30 | EKF-RBG vs DeepEnsemble | 11.220 | 10.271 | +0.954 | +9.05 % | [+0.715, +1.057] | 0/12 | 0.0005 | **0.0020** |
| 60 | EKF-RBG vs DeepEnsemble | 19.505 | 17.956 | +1.612 | +9.16 % | [+1.141, +1.901] | 1/12 | 0.0010 | **0.0029** |

**All four are significant at 0.05 after Holm correction, and every confidence interval excludes zero.** Both of E18's questions
now have tested answers:

* **Q1, the ReplayBG physiology is a real improvement on the previous twin.** −2.73 % at 30 min and −6.28 % at 60 min, 10 of 12
  patients in both, p_Holm 0.0068. This was previously reported only as a win count.
* **Q2, the best twin still loses to the deep ensemble, and not marginally.** +9.05 % and +9.16 %, with the twin ahead in 0 of 12
  and 1 of 12 patients. This is the project's cleanest result.

## Secondary family: test CRPS, Holm within its own block

| horizon | comparison | median diff | median % | 95 % CI | RBG better in | p | p Holm |
|---|---|---|---|---|---|---|---|
| 30 | EKF-RBG vs EKF-new | −0.346 | −3.07 % | [−0.519, −0.103] | 10/12 | 0.0269 | 0.0269 |
| 60 | EKF-RBG vs EKF-new | −1.059 | −5.55 % | [−1.313, −0.332] | 10/12 | 0.0122 | 0.0244 |
| 30 | EKF-RBG vs DeepEnsemble | +1.045 | +11.44 % | [+0.799, +1.179] | 0/12 | 0.0005 | 0.0020 |
| 60 | EKF-RBG vs DeepEnsemble | +1.880 | +12.26 % | [+1.525, +2.477] | 0/12 | 0.0005 | 0.0020 |

All four also survive Holm. The held-out split agrees with validation in direction and significance everywhere, which is the
strongest thing that can be said for the ordering on this data set.

## Independent confirmation of the test itself

Every p was recomputed with an exact two-sided sign-flip permutation test over all 2^12 = 4096 assignments (`p_perm_check`,
the D45 method), a different statistic resting on different assumptions. The two agree throughout: 0.0029 vs 0.0034,
0.0054 vs 0.0049, 0.0005 vs 0.0005, 0.0010 vs 0.0010 on validation. The largest disagreement anywhere is on the test split at
30 min (0.0166 vs 0.0269), which does not change its verdict. The Wilcoxon results are therefore not an artefact of the
signed-rank assumptions. `p_perm_check` is uncorrected and is a diagnostic only; the decisions rest on `p_holm`.

## E21: the direction is unambiguous, a p-value is unobtainable

| split | horizon | median R=225 | median R free | median diff | median % | 95 % CI | worse in |
|---|---|---|---|---|---|---|---|
| val | 30 | 13.177 | 11.489 | +1.689 | +14.79 % | [+1.343, +2.076] | 4/4 |
| val | 60 | 20.648 | 19.581 | +1.067 | +5.74 % | [+0.469, +1.722] | 4/4 |
| test | 30 | 11.487 | 10.192 | +1.296 | +12.71 % | [+1.118, +1.588] | 4/4 |
| test | 60 | 18.103 | 17.484 | +0.618 | +3.54 % | [+0.464, +0.936] | 4/4 |

Fixing the sensor noise made every cell worse in **all four patients**, and the pre-registered 5 % materiality threshold is
crossed at both validation horizons, exactly as E21 reported. What E22 adds is why no test accompanies it:

| n | smallest two-sided Wilcoxon p that can occur | after Holm over 4 |
|---|---|---|
| 3 | 0.250 | 1.000 |
| 4 | 0.125 | 0.500 |
| 5 | 0.0625 | 0.250 |
| 12 | 0.000488 | 0.00195 |

**With four patients the test cannot return anything below 0.125 even when all four move the same way.** E21's own definition
said "with four patients no significance test is claimed", and that was the correct call for the correct reason. E22 confirms it
rather than patching it. The three-patient insulin-response analysis has a floor of 0.25.

The confidence intervals above are weak for the same reason and should not be leaned on: with n = 4 only
**35 distinct bootstrap resamples exist** (C(7,4)), against 1,352,078 at n = 12. They are reported as description, not inference.

## What this does and does not settle

Settled, for these twelve people: ReplayBG beats the previous twin, and the deep ensemble beats ReplayBG, both at
p_Holm < 0.03 on validation and on test, confirmed by two independent tests, with intervals excluding zero.

Not settled: anything about the population. Twelve patients puts the Wilcoxon floor at 0.000488, so the smallest p obtainable
is close to what was observed, and significance here means the ordering was consistent across these twelve, not that it
generalises. E11 independently finds the same ordering on 23 AZT1D subjects at p of 1e-6 to 3e-5, but with the **old** EKF;
arm RBG has never been run on AZT1D. That run, not more statistics on Ohio, is what would establish generality.

The 0.21 % pass-mark miss is untouched by all of this; D74 already records that it decides nothing.
