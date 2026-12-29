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

## Obtained 2026-12-29, both read in full
| File | Paper | What it gave us |
|---|---|---|
| `cappon2023_whitebox.pdf` | **Cappon, Prendin, Facchinetti, Sparacino, Del Favero.** "Individualized Models for Glucose Prediction in Type 1 Diabetes: Comparing Black-Box Approaches to a Physiological White-Box One." *IEEE TBME* 70(11):3105--3115, 2023. doi 10.1109/tbme.2023.3276193 | The decisive paper. Uses **OhioT1DM**, the same 12 patients as us. Its white-box loses by about 25 %, and it explains that by **structural rigidity**, not by our identification mechanism. Crucially it fits physiological parameters only, with the filter's noise held fixed, while we fit the noise — which is why our twin can abandon its physiology and theirs cannot. See D72 |
| `rubinfalcone2024.pdf` | **Rubin-Falcone, Lee, Wiens.** "Learning control-ready forecasters for Blood Glucose Management." *Comput. Biol. Med.* 180:108995, 2024. doi 10.1016/j.compbiomed.2024.108995 | Confirms E16's description was right. Formalises treatment confounding with a causal diagram and remedies it by two-stage training on correction boluses; evaluates real control performance (81.1 % vs 53.6 % time in range) on a simulator plus proxy metrics on three cohorts including OhioT1DM. Point-forecast throughout |

## Still wanted — both low priority now
| File name | Paper | Why, and why it can wait |
|---|---|---|
| `calzavara2026_phynet.pdf` | **Calzavara, Prendin, Cappon, Del Favero, Facchinetti.** "PhyNet: A Physiology-Constrained Monotonic Neural Network for Safe and Explainable Blood Glucose Forecasting." *IEEE TBME*, 2026. doi 10.1109/TBME.2026.3730324 | Abstract only. Reports 0 % unsafe recommendations against up to 64.3 % on 848 subjects. Would confirm whether its constraint is architectural or a penalty, and whether it touches uncertainty. Nothing in our write-up depends on the answer |
| `kushner2020.pdf` | **Kushner, Breton, Sankaranarayanan.** *Diabetes Technol. Ther.* 22(12):883--891, 2020. doi 10.1089/dia.2020.0061 | Our notes claim it constrains insulin weights so more insulin cannot raise predicted glucose; **the abstract does not say that**. Cheapest fix is to delete the claim rather than buy the paper |

Papers read via open access and recorded in `docs/PRIOR_WORK_RESPONSE.md`: Ibrahim et al. 2026 (full text) and Namazi &
Shakeri 2026 (most of the text).

Optional, only if easy:
- `hovorka2002.pdf` — Hovorka et al., Am J Physiol Endocrinol Metab 282:E992-E1007, 2002 (the glucose subsystem the 2004 model builds on).
- `dallaman2007.pdf` — Dalla Man, Rizza, Cobelli, IEEE TBME 54(10):1740-1749, 2007 (the meal model behind the MI-OMM and ReplayBG lineage).
