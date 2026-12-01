# uq-diabetes — Εκτίμηση αβεβαιότητας στην πρόβλεψη γλυκόζης (T1D) με Ψηφιακά Δίδυμα

Συγκριτική αξιολόγηση **φυσιολογικών ψηφιακών διδύμων με Bayesian φιλτράρισμα** (KF / EKF / UKF σε μοντέλο Bergman) και **πιθανοτικής βαθιάς μάθησης** (heteroscedastic LSTM, MC-dropout, deep ensembles, + conformal prediction) στο OhioT1DM, ως προς:
**ακρίβεια** · **ποιότητα αβεβαιότητας** (calibration / coverage / CRPS) · **υπολογιστικό κόστος & latency**.

- 📋 Ερευνητικό σχέδιο: [docs/research_plan.md](docs/research_plan.md)
- 📚 Βιβλιογραφία: [docs/literature.md](docs/literature.md)
- 📊 Αναφορές πειραμάτων: [docs/reports/](docs/reports/)

## Δομή

```
src/uqgluc/          πακέτο Python
  data.py            φόρτωση OhioT1DM XML, πλέγμα 5', εισόδοι ινσουλίνης/CHO, σημεία πρόβλεψης
  filters.py         ψηφιακά δίδυμα: LinearKF, BergmanEKF, BergmanUKF (+ latency)
  nets.py            LSTM με Gaussian NLL, MC-dropout, deep ensemble (+ latency)
  metrics.py         split-conformal, RMSE/MARD/NLL/CRPS/CalErr/PICP/MPIW
  sim.py             συνθετικά δεδομένα σε μορφή OhioT1DM (smoke tests)
experiments/
  run_benchmark.py   πλήρες πείραμα → results/<run>/ (CSV, figures, summary.md)
notebooks/
  colab_runner.ipynb εκτέλεση στο Google Colab (GPU), δεδομένα από Google Drive
results/<run>/       αποτελέσματα κάθε run (μικρά CSV/PNG στο git, preds.npz όχι)
docs/                σχέδιο, βιβλιογραφία, αναφορές
archive/prototype_v0 το αρχικό prototype (ohio_uq.py + notebook)
references/          Zotero export
```

## Εκτέλεση

```bash
pip install -e . tabulate
# smoke test (συνθετικά δεδομένα, ~2-3 λεπτά)
python experiments/run_benchmark.py --synthetic --quick --out results/smoke
# πλήρες baseline στα πραγματικά δεδομένα
python experiments/run_benchmark.py --data OhioT1DM --out results/E01_baseline --n-jobs 12
```

Στο Colab: άνοιξε `notebooks/colab_runner.ipynb`, πρόσθεσε το secret `GH_TOKEN` και βάλε τα δεδομένα στο `MyDrive/uq-diabetes/OhioT1DM/`.

## Δεδομένα

Το OhioT1DM διανέμεται με **Data Use Agreement** και **δεν** περιλαμβάνεται στο repo (`.gitignore`).
Αναμενόμενη δομή: `OhioT1DM/**/{pid}-ws-training.xml` και `{pid}-ws-testing.xml`.

## Πειράματα

| Run | Περιγραφή | Αναφορά |
|---|---|---|
| E01_baseline | KF/EKF/UKF vs DNN/MC-dropout/Ensemble (+CP), 12 ασθενείς, 30/60 min | [docs/reports/E01_baseline.md](docs/reports/E01_baseline.md) |
