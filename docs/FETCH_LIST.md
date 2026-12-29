# Papers to fetch by hand (university access)

Updated 2026-12-29. Save each PDF into `literature_pdfs/` (git-ignored, never commit) under the file name given, so the
next session finds it. Publisher pages block automated access, and a twin model is only built after its equations are
checked against the primary paper.

## Already in `literature_pdfs/` — nothing to do
| File | Paper | Read? |
|---|---|---|
| `hovorka.pdf` | Hovorka et al., Physiological Measurement 25(4):905-920, 2004 | Read; equations and tables implemented in `code/uqgluc/twin2.py` (model H04) |
| `kanderian.pdf` | Kanderian, Weinzimer, Voskanyan, Steil, J Diabetes Sci Technol 3(5):1047-1057, 2009 | Read; implemented in `code/uqgluc/twin2.py` (model MVP) |
| `replaybg2023.pdf` | Cappon et al., "ReplayBG", IEEE TBME 70(11), 2023 | Equations (1)-(5) read; implemented in `code/uqgluc/twin3.py` (model RBG). Priors come from the public code, not the paper |
| `replaybgsupplementa.pdf` | Supplement of the above | Read: it contains **identification results only**, no equations and no prior tables, so it does not settle the paper-versus-code differences recorded in D67 |
| `faggionato2024_miomm.pdf` | Faggionato et al., MI-OMM, IEEE TBME 2024 | Equations 1-10 read. **Parameter and prior tables (pages 10+) not read.** MI-OMM is not built |

## Still wanted — now in priority order (see `docs/PRIOR_WORK_RESPONSE.md`)
| # | File name | Paper | Why |
|---|---|---|---|
| 1 | `cappon2023_whitebox.pdf` | **Cappon, Prendin, Facchinetti, Sparacino, Del Favero.** "Individualized Models for Glucose Prediction in Type 1 Diabetes: Comparing Black-Box Approaches to a Physiological White-Box One." *IEEE TBME* 70(11):3105--3115, 2023. doi 10.1109/tbme.2023.3276193 | **The most important paper for this project.** Its abstract already states our central result: black-box beats a UVA/Padova-inspired white-box with individualised MCMC parameters in a particle filter, on 12 free-living people. We need the full text to learn *why* their white-box lost and how that compares with our "the filter tracks the sensor" explanation. The Unpaywall copy returns HTTP 418; IEEE needs institutional access |
| 2 | `calzavara2026_phynet.pdf` | **Calzavara, Prendin, Cappon, Del Favero, Facchinetti.** "PhyNet: A Physiology-Constrained Monotonic Neural Network for Safe and Explainable Blood Glucose Forecasting." *IEEE TBME*, 2026. doi 10.1109/TBME.2026.3730324 | Abstract only so far. Reports 0 % unsafe recommendations against up to 64.3 % for baselines on 848 subjects. Needed to see whether the constraint is architectural or a penalty, and whether it touches uncertainty at all |
| 3 | `kushner2020.pdf` | **Kushner, Breton, Sankaranarayanan.** "Multi-Hour Blood Glucose Prediction in Type 1 Diabetes: A Patient-Specific Approach Using Shallow Neural Network Models." *Diabetes Technol. Ther.* 22(12):883--891, 2020. doi 10.1089/dia.2020.0061 | Our notes describe this as constraining insulin weights so more insulin cannot raise predicted glucose. **The abstract does not say that**, so our description is probably wrong and must be corrected or dropped |
| 4 | `rubinfalcone2024.pdf` | Rubin-Falcone et al. 2024, PMC11426357 | E16's prior-work table describes a two-stage training scheme using well-timed bolus-meal pairs. **A search could not confirm that such a paper exists**, Europe PMC timed out twice and the article page returned 403. Either find it or remove the citation |

Papers already read properly are recorded in `docs/PRIOR_WORK_RESPONSE.md`: Ibrahim et al. 2026 (full text) and Namazi &
Shakeri 2026 (most of the text).

Optional, only if easy:
- `hovorka2002.pdf` — Hovorka et al., Am J Physiol Endocrinol Metab 282:E992-E1007, 2002 (the glucose subsystem the 2004 model builds on).
- `dallaman2007.pdf` — Dalla Man, Rizza, Cobelli, IEEE TBME 54(10):1740-1749, 2007 (the meal model behind the MI-OMM and ReplayBG lineage).
