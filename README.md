# DX799S O1 Data Science Capstone — Milestone Two

Triet Pham — Summer 2026

Consumer credit default risk across two datasets: the Kaggle Credit Risk dataset
(~29k loan applications, target `loan_status`) and the UCI Statlog German Credit
dataset (1,000 applications, target `bad`). Every weekly technique is applied to
both datasets so each conclusion is tested on a large, numeric-heavy book and a
small, categorical-heavy one.

## Contents

| File | Week | Techniques |
|---|---|---|
| `Week8_CreditRisk_KNN.ipynb` | 8 | K-nearest neighbors; Euclidean, Manhattan, Minkowski (CV-tuned p), and cosine distance metrics; feature scaling; k chosen by cross-validation |
| `Week9_CreditRisk_GradientBoosting.ipynb` | 9 | Gradient boosting: hand-built residual booster, learning rate / n_estimators trade-off, weak-learner depth, regularization, early stopping vs. random forest |
| `Week10_CreditRisk_KMeans.ipynb` | 10 | K-means: fruit example reproduced, scaling, elbow method, silhouette score, Euclidean-only update step, cluster risk profiles |
| `Week11_CreditRisk_DBSCAN_Hierarchical.ipynb` | 11 | DBSCAN (ε via k-distance elbow, MinPts, core/border/noise) and hierarchical agglomerative clustering (four linkage rules, dendrograms, Ward vs. k-means) |
| `Milestone2_CreditRisk.docx` | — | Milestone Two summary document (breadth Weeks 8–11; depth on Weeks 9 and 11) |
| `credit_risk_dataset.csv` | — | Kaggle Credit Risk dataset (Tse, 2020) |
| `german_credit_data.csv` | — | UCI Statlog German Credit dataset (Hofmann, 1994) |

## Reproducing

Each notebook is self-contained: place both CSVs in the working directory and run
all cells (Python 3.11, scikit-learn ≥ 1.8, SciPy, pandas, seaborn). All analyses
use `RANDOM_STATE = 42` and a stratified 80/20 train/test split; all reported
numbers are held-out test results. Each notebook ends with a Conclusions section
answering the week's reading "Think About It" questions.
