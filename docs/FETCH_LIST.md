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

## Still wanted
| File name | Paper | Why |
|---|---|---|
| `padova_whitebox_vs_blackbox.pdf` | "Individualized Models for Glucose Prediction in Type 1 Diabetes: Comparing Black-box Approaches to a Physiological White-box One" (University of Padova; the unipd.it PDF returns 403) | The closest published comparison to this project: an individualised physiological model with a particle filter against black-box models. Currently cited in the report as "not read" |

Optional, only if easy:
- `hovorka2002.pdf` — Hovorka et al., Am J Physiol Endocrinol Metab 282:E992-E1007, 2002 (the glucose subsystem the 2004 model builds on).
- `dallaman2007.pdf` — Dalla Man, Rizza, Cobelli, IEEE TBME 54(10):1740-1749, 2007 (the meal model behind the MI-OMM and ReplayBG lineage).
