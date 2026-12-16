# CSE382 – Final Project Report (Milestone 2)
## City Hotel (H2) Booking Demand: Regression, Classification and Clustering

**Repository:** https://github.com/Mahmoud-Elghopashy444/hotel-ml-cse382
**Submitted commit:** `<fill in the final commit SHA>`

All numbers in this report are produced by the code in this repository with `seed = 42`
(see Section 11 for the exact commands). Tables are in `outputs/tables/`, figures in `outputs/figures/`.

---

## 1. Team and contributions

| Member | Student ID | GitHub | Milestone 1 | Milestone 2 (files → spec sections) |
|---|---|---|---|---|
| Mahmoud Mohamed Abdelsadek | 2400669 | Mahmoud-Elghopashy444 | Task A, coordination | Data loading/cleaning, EDA and skew/outlier summary, temporal split + CV, config, CLI application, README/requirements, submission (`data.py`, `eda.py`, `split.py`, `config.yaml`, `main.py`) → §5, §6, §13, §14, §17 |
| Youssef Mohamed Elkady | 2201500 | youssefmelkady | Task A | ADR regression features/exclusions, preprocessing pipeline, regression models and search spaces, RandomizedSearchCV tuning engine (`features.py`, `pipeline.py`, `models.py`, `tuning.py`) → §7, §11 |
| Mostafa Ahmed Mohamed | 2300389 | mostafatata1808-droid | Task B | IsCanceled models and search spaces, shared task protocol, final comparison, CV-based model selection, decision threshold, test evaluation, saved artifacts (`classification.py`, `tasks.py`, `experiments.py`) → §8, §12 |
| Hazem Mohamed Mahmoud | 2400318 | hazemmhmd78-prog | Task B | PCA/LDA experiments, leakage audit and feature ablation, automated tests (`dimred.py`, `ablation()`, `tests/`) → §9, §16 |
| Karim Ashraf Abada | 2401337 | karim9116 | Task C | Agglomerative clustering + dendrogram (sampling), DBSCAN + k-distance, per-cluster silhouette, inference for new bookings (`cluster_compare.py`, `cluster_silhouette.py`, `inference.py`) → §10, §5/§13 (predict) |
| Mazen Ashraf Sobhy | 2400706 | mazenashraf547 | Task C | Clustering features and preprocessing (IsRepeatedGuest fix), K-Means and GMM optimisation, selection rule, cluster profiles and interpretation (`clustering.py`, `cluster_compare.py`) → §10, §11 |


---

## 2. Corrections to Milestone 1

| # | Milestone 1 issue | Correction in Milestone 2 |
|---|---|---|
| 1 | `src/data.py` used `select_dtypes(include="str")`, which only works on pandas 3 and raises `TypeError` on pandas 2.x. `requirements.txt` had no versions. | Text columns are detected in a way that works on pandas 2 and 3. `requirements.txt` pins the exact versions that reproduce this report; `requirements-compat.txt` is for older Python. |
| 2 | `Country` was removed from classification as check-in leakage but still used for regression (same booking-time prediction point). | `Country` removed from regression too (`src/features.py` `EXCLUDED`). Cost: CV RMSE 22.84 → 22.87 for Linear Regression, i.e. nothing. |
| 3 | Clustering standardised the 0/1 flag `IsRepeatedGuest`. With only 2.5% ones the scaled value is about 6, so this single flag dominated the Euclidean distance (Milestone 1 cluster 4 was exactly the repeated guests; the hierarchical clustering split only on it). | 0/1 flags are now passed through unscaled, like the one-hot columns (`src/clustering.py`, `BINARY_FEATURES`). The Milestone 1 K-Means tables/figures (`kmeans_*`) are kept as history; Milestone 2 results are in `cluster_*` / `clustering_*`. |
| 4 | No `config.yaml`, no saved artifacts, CLI without `--task/--model`, no inference. | `config.yaml`, `artifacts/`, new CLI commands (`tune`, `evaluate`, `train`, `pca`, `cluster`, `predict`, `results`, `info`, `run-all`). |
| 5 | `explore.py` duplicated `main.py train`. | Removed. |
| 6 | Sorting by arrival date used an unstable sort, so the order of same-day bookings (and therefore fold boundaries) could depend on the pandas version. | Stable sort. Together with correction 2, Linear Regression CV RMSE moves from 22.84 to 22.86. |

---

## 3. Data understanding and preprocessing (summary)

Unchanged from Milestone 1 except the corrections above (details in `reports/milestone1_progress_report.md`):

* 79,330 rows × 31 columns; 168 invalid rows removed (167 zero-guest bookings, 1 ADR = 5,400 entry error) → **79,162 rows**.
* True missing values: `Children` (4) → 0, `Country` (24) → "Unknown". `Agent`/`Company` "NULL" means "no agent/company" and is its own category.
* 25,902 exact duplicate rows are kept (no booking ID; most likely several rooms of one group booking). Because the split is by arrival date, identical rows almost always fall in the same split.
* Skew and outliers for every numeric column (`tables/numeric_summary.csv`: ranges, mean/quartiles, skewness, IQR-rule outlier counts). The count variables are strongly right-skewed (e.g. DaysInWaitingList, PreviousCancellations, Babies). These are genuine rare values, not errors, so they are kept. Linear models see them after scaling; tree models are insensitive to them; clustering uses log1p for LeadTime/TotalNights/ADR.
* ADR is right-skewed and has a strong upward trend (86.0 → 103.5 → 117.7 mean per year) and seasonality, which is why all supervised evaluation is **temporal**.
* **Split:** train = arrivals 2015-07-01 … 2017-04-30 (63,971 rows); test = arrivals 2017-05-01 … 2017-08-31 (15,191 rows), used once at the end.
* **Validation:** `TimeSeriesSplit` with 5 folds, each validation block = 10% of the training rows, always later than its training rows. The same folds are used for baselines, tuning, PCA/LDA and model selection.
* **Supervised preprocessing** (inside a scikit-learn `Pipeline`, so refitted in every fold): numeric → median imputation + `StandardScaler`; categorical → constant imputation + `OneHotEncoder(min_frequency=50, handle_unknown="infrequent_if_exist")`. Engineered: `TotalNights`, `TotalGuests`. 138 (regression) / 139 (classification) columns after encoding.

---

## 4. Task A – ADR regression

**Prediction point:** when the booking is made and the price is quoted. **Features (25):** lead time, arrival date parts, nights, guests, repeated guest, previous (non-)cancellations, waiting-list days, special requests, month, meal, market segment, distribution channel, reserved room type, deposit type, customer type, agent, company. Exclusions: see the leakage audit (Section 9).

**Models.** Dummy (mean) and Linear Regression are reference models without hyperparameters. The four compared model families are Ridge, K-Nearest Neighbors, Random Forest and XGBoost (ensemble/boosting). *Baseline* = library defaults.

**Tuning.** `RandomizedSearchCV`, 12 candidates per model, scored on the 5 time-series folds, optimisation metric = RMSE (`outputs/tables/tuning_summary_regression.csv`, all candidates in `tuning_regression_*_candidates.csv`).

| Model | Search space | Best configuration |
|---|---|---|
| Ridge | alpha ~ loguniform(1e-3, 1e3) | alpha = 17.7 |
| KNN | n_neighbors ~ randint(5, 60); weights ∈ {uniform, distance} | k = 48, distance |
| Random Forest | n_estimators ∈ {100,200,300}; max_depth ∈ {None,10,20,30}; min_samples_leaf ∈ {1,2,5,10}; max_features ∈ {1.0,0.5,sqrt} | 100 trees, depth 30, leaf 1, sqrt |
| XGBoost | n_estimators 200–800; learning_rate 0.02–0.3 (log); max_depth 3–10; min_child_weight 1–10; subsample 0.6–1; colsample_bytree 0.5–1; reg_lambda 0.1–10 (log) | 720 trees, lr 0.176, depth 3, mcw 9, subsample 0.68, colsample 0.57, λ 3.5 |

**Results** (`outputs/tables/final_comparison_regression.csv`, `figures/regression_baseline_vs_tuned.png`):

| Model | Config | CV MAE | CV RMSE | CV R² | Test MAE | Test RMSE | Test R² | Fit time (s) |
|---|---|---|---|---|---|---|---|---|
| Dummy (mean) | – | 27.52 | 37.95 | -0.163 | 38.48 | 52.06 | -0.627 | 0.2 |
| Linear Regression | – | 16.41 | 22.86 | 0.560 | 18.24 | 25.24 | 0.618 | 0.4 |
| Ridge | baseline | 16.26 | 22.73 | 0.566 | 18.26 | 25.29 | 0.616 | 0.2 |
| Ridge | tuned | 16.12 | 22.64 | 0.571 | 18.30 | 25.41 | 0.613 | 0.4 |
| KNN | baseline | 20.13 | 28.32 | 0.303 | 25.00 | 34.53 | 0.284 | 0.2 |
| KNN | tuned | 19.86 | 27.84 | 0.336 | 25.48 | 34.88 | 0.270 | 0.2 |
| Random Forest | baseline | 16.89 | 24.66 | 0.495 | 18.63 | 25.86 | 0.599 | 8.8 |
| Random Forest | tuned | 15.35 | 22.15 | 0.599 | 21.40 | 28.87 | 0.500 | 1.6 |
| XGBoost | baseline | 15.82 | 21.98 | 0.594 | 17.78 | 24.49 | 0.640 | 0.5 |
| **XGBoost** | **tuned** | **14.87** | **21.00** | **0.638** | **17.13** | **23.64** | **0.665** | 1.9 |

**Selection rule:** lowest CV RMSE → **tuned XGBoost** (saved as `artifacts/regression_model.joblib`).

![Regression: baseline vs tuned](../outputs/figures/regression_baseline_vs_tuned.png)

![Selected regression model on the test set](../outputs/figures/regression_test_predictions.png)

**Interpretation.**
* Tuning improved every model on CV (XGBoost 21.98 → 21.00, Random Forest 24.66 → 22.15). On the test period tuned XGBoost is also the best model (MAE 17.1, R² 0.66).
* Tuned Random Forest is better on CV but worse on test (RMSE 28.9). Its best configuration (deep trees, `sqrt` features) fits the 2015–2016 price level closely, and trees cannot extrapolate the price increase into summer 2017. This is exactly why the test set was not used for selection: CV chose XGBoost, which also generalises best.
* KNN is weak (R² ≈ 0.3): Euclidean distance on 138 mostly one-hot columns is not a good similarity for prices.
* `figures/regression_test_predictions.png`: predictions follow the monthly pattern but are about 8–12 lower than the actual mean ADR in summer 2017; the remaining error is mostly the yearly price trend. ADR = 0 (complementary) bookings are the largest individual errors.
* Most important features (`figures/regression_feature_importance.png`, XGBoost gain): booking agent (Agent 9 is the largest online agent), number of guests, the Complementary segment (ADR ≈ 0), reserved room type and meal plan.

---

## 5. Task B – IsCanceled classification

**Prediction point:** when the booking is entered in the system (the hotel wants to flag risky bookings right away). **Features (26):** the regression features plus ADR (the quoted price is part of the booking). The class balance is 41.6% canceled in train, so PR-AUC is used as the main metric alongside ROC-AUC.

**Models:** Dummy (majority, reference), Logistic Regression, Gaussian Naive Bayes, Random Forest, XGBoost.

**Tuning:** `RandomizedSearchCV`, 12 candidates, metric = PR-AUC (average precision), same folds.

| Model | Search space | Best configuration |
|---|---|---|
| Logistic Regression | C ~ loguniform(1e-3, 1e2); class_weight ∈ {None, balanced} | C = 0.17, None |
| Gaussian NB | var_smoothing ~ loguniform(1e-12, 0.1) | 0.029 |
| Random Forest | n_estimators ∈ {100,200,300}; max_depth ∈ {None,10,20,30}; min_samples_leaf ∈ {1,2,5,10}; max_features ∈ {sqrt,0.3,0.5}; class_weight ∈ {None, balanced} | 100 trees, depth 10, leaf 2, 0.3, balanced |
| XGBoost | as for regression + scale_pos_weight ∈ {1, 1.4} | 360 trees, lr 0.02, depth 6, mcw 5, subsample 0.60, colsample 0.97, λ 0.41, spw 1.4 |

**Results** (`outputs/tables/final_comparison_classification.csv`; threshold 0.5):

| Model | Config | CV F1 | CV ROC-AUC | CV PR-AUC | Test Acc. | Test Prec. | Test Rec. | Test F1 | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Dummy | – | 0.000 | 0.500 | 0.415 | 0.574 | 0.000 | 0.000 | 0.000 | 0.500 | 0.426 |
| Logistic Regression | baseline | 0.691 | 0.838 | 0.835 | 0.750 | 0.726 | 0.662 | 0.692 | 0.816 | 0.811 |
| Logistic Regression | tuned | 0.691 | 0.839 | 0.836 | 0.750 | 0.730 | 0.657 | 0.691 | 0.816 | 0.811 |
| Gaussian NB | baseline | 0.500 | 0.763 | 0.728 | 0.682 | 0.822 | 0.324 | 0.465 | 0.742 | 0.688 |
| Gaussian NB | tuned | 0.609 | 0.768 | 0.751 | 0.672 | 0.609 | 0.646 | 0.627 | 0.746 | 0.731 |
| Random Forest | baseline | 0.670 | 0.839 | 0.824 | 0.755 | 0.786 | 0.583 | 0.669 | 0.828 | 0.813 |
| **Random Forest** | **tuned** | 0.700 | **0.854** | **0.845** | 0.755 | 0.792 | 0.577 | 0.668 | 0.832 | **0.817** |
| XGBoost | baseline | 0.707 | 0.837 | 0.832 | 0.755 | 0.759 | 0.622 | 0.684 | 0.828 | 0.815 |
| XGBoost | tuned | 0.723 | 0.852 | 0.845 | 0.757 | 0.765 | 0.619 | 0.685 | 0.829 | 0.815 |

**Selection rule:** highest CV PR-AUC → **tuned Random Forest** (0.8452 vs 0.8448 for tuned XGBoost – practically a tie; both are within 0.002 on test as well).

![Classification: baseline vs tuned](../outputs/figures/classification_baseline_vs_tuned.png)

![ROC and PR curves on the test set](../outputs/figures/classification_roc_pr_curves.png)

**Decision threshold.** With 0.5 the model misses ~42% of cancellations. The threshold is chosen on *out-of-fold CV probabilities of the training period* (maximise F1) → **0.36**. On the test set this gives Accuracy 0.718, Precision 0.631, **Recall 0.812**, **F1 0.710** (vs F1 0.668 at 0.5). The test set was not used to choose it. Confusion matrices: `figures/classification_test_confusion_matrices.png` (all tuned models, 0.5) and `figures/classification_selected_confusion_matrix.png` (selected model, 0.36); curves: `figures/classification_roc_pr_curves.png`.

**Interpretation.**
* Tuning helped every family (largest gains: Naive Bayes F1 0.50 → 0.61 from more smoothing; Random Forest PR-AUC 0.824 → 0.845 from shallower, class-balanced trees).
* Test scores are 0.02–0.03 lower than CV: the test period (summer 2017) has more cancellations (42.6% vs 41.6% in training) and different agents/segments; the drop is the same for all models, so the ranking is stable.
* ROC-AUC ≈ 0.83 is realistic for booking-time information only. With the leaky columns from Section 9 it is easy to reach > 0.95, which would not be achievable in practice.
* **Feature reliance check** (`tables/classification_ablation.csv`, tuned RF, CV): removing `DepositType` lowers PR-AUC 0.845 → 0.812; removing `ADR` changes it by < 0.001. So the model does not depend on ADR (the possible leakage risk raised in Milestone 1), but it does use `DepositType`. "Non Refund" bookings are 99% canceled in H2, which is known to be a recording artefact (many are group allotments that are released). `DepositType` is agreed at booking time, so we keep it, but we report this dependence.

---

## 6. PCA and LDA

`src/dimred.py`, `python main.py pca`; tables `pca_explained_variance.csv`, `pca_lda_comparison.csv`; figures `pca_explained_variance.png`, `lda_projection.png`.

* PCA is fitted on the preprocessed (scaled + one-hot) training features. 95% of the variance needs **27 components** for regression (138 inputs) and **28** for classification (139 inputs); PC1 explains only 14%, so the information is spread out. 95% is the standard rule of thumb; the curve has no clear elbow (`pca_explained_variance.png`).
* PCA and LDA are pipeline steps (`prep → reduce → model`), so they are refitted on the training part of every CV fold.
* All comparisons use the tuned hyperparameters of each model and 5-fold time-series CV.

| Task | Model | Features | Main CV metric | Other |
|---|---|---|---|---|
| Regression | Ridge | Original | RMSE 22.64 | R² 0.571 |
| Regression | Ridge | PCA (27) | RMSE 30.93 | R² 0.153 |
| Regression | XGBoost | Original | RMSE 21.00 | R² 0.638 |
| Regression | XGBoost | PCA (27) | RMSE 25.96 | R² 0.440 |
| Classification | Logistic Regression | Original | PR-AUC 0.836 | F1 0.691, ROC-AUC 0.839 |
| Classification | Logistic Regression | PCA (28) | PR-AUC 0.827 | F1 0.698, ROC-AUC 0.829 |
| Classification | Logistic Regression | LDA (1) | PR-AUC 0.829 | F1 0.685, ROC-AUC 0.832 |
| Classification | Random Forest | Original | PR-AUC 0.845 | F1 0.700, ROC-AUC 0.854 |
| Classification | Random Forest | PCA (28) | PR-AUC 0.809 | F1 0.697, ROC-AUC 0.822 |
| Classification | Gaussian NB | Original | PR-AUC 0.751 | F1 0.609, ROC-AUC 0.768 |
| Classification | Gaussian NB | PCA (28) | PR-AUC 0.768 | F1 0.651, ROC-AUC 0.777 |
| Classification | Gaussian NB | LDA (1) | PR-AUC 0.821 | F1 0.660, ROC-AUC 0.826 |

**Interpretation.**
* PCA hurts every regression model strongly. PCA keeps directions of high *input* variance, but the 5% it throws away contains rare but price-relevant one-hot columns (room types, segments). Unsupervised compression ignores the target.
* For classification PCA costs a little for Logistic Regression and more for Random Forest (trees lose the ability to split on single meaningful columns), but it helps Gaussian NB: the components are uncorrelated, which suits the NB independence assumption.
* LDA projects onto **one** component (binary target → at most C−1 = 1). For Logistic Regression it keeps almost all the performance (PR-AUC 0.829 vs 0.836) with 1 instead of 139 features. For Naive Bayes it is the best representation by far (0.751 → 0.821), because a single discriminant axis removes the correlated, non-Gaussian one-hot inputs that NB handles poorly. `lda_projection.png` shows the two classes overlap substantially along that axis, which matches ROC-AUC ≈ 0.83.
* Conclusion: the deployed models keep the original features (best CV for both tasks); PCA/LDA are useful only for the simple models (NB) or for compact/visual representations.

![PCA cumulative explained variance](../outputs/figures/pca_explained_variance.png)

![LDA projection](../outputs/figures/lda_projection.png)

---

## 7. Task C – Clustering

`src/cluster_compare.py`, `python main.py cluster --algorithm all`.

**Features (12, justified in Milestone 1):** LeadTime, TotalNights, WeekendShare, Adults, Kids, ADR, TotalOfSpecialRequests, IsRepeatedGuest, MarketSegment, CustomerType, DepositType, Meal. `log1p` on LeadTime/TotalNights/ADR, `StandardScaler` on numeric columns, one-hot (min frequency 200) for categories, 0/1 flags unscaled (correction 3) → 27 columns. No outcome or post-booking column is used (Section 9).

**Protocol.**
* K-Means and GMM are fitted on **all 79,162 rows**. Agglomerative needs O(n²) memory, and DBSCAN is slow in this dimension, so both are fitted on a **fixed random sample of 10,000 rows** (seed 42). That sample is also where all algorithms are scored, so the metrics are comparable.
* *Baseline* = library defaults (K-Means k = 8; Agglomerative k = 2, ward; DBSCAN eps = 0.5, min_samples = 5; GMM with 8 components, full covariance, because the default of 1 component is not a clustering).
* *Optimisation grids*: K-Means k = 2–10 × init {k-means++, random} (n_init = 10); Agglomerative k = 2–10 × linkage {ward, complete, average, single}; DBSCAN min_samples {5,10,20,40} × eps from the k-distance curve (80–99% quantiles, `figures/dbscan_k_distance.png`); GMM k = 2–10 × covariance {full, diag, tied, spherical} (BIC also recorded).
* *Validity rules*: a configuration is rejected if a cluster holds < 1% of points, or (DBSCAN) noise > 10%. Tiny clusters are outliers, not segments.
* *Selection criterion (unsupervised only)*: the best average of the Silhouette rank (higher is better) and the Davies–Bouldin rank (lower is better) among valid configurations. Silhouette alone is flat (0.13–0.19 for K-Means) and changes with the init, so the first-local-peak rule of Milestone 1 proved unstable on the full grid. IsCanceled is never used here.

| Algorithm | Config | Parameters | k | Silhouette | Davies–Bouldin | Valid |
|---|---|---|---|---|---|---|
| K-Means | baseline | k=8, k-means++ | 8 | 0.163 | 1.610 | yes |
| K-Means | optimized | k=6, k-means++, n_init=10 | 6 | 0.165 | 1.519 | yes |
| Agglomerative | baseline | k=2, ward | 2 | 0.318 | 1.384 | yes |
| Agglomerative | optimized | k=2, complete | 2 | 0.530 | 0.889 | yes |
| DBSCAN | baseline | eps=0.5, min_samples=5 | 333 | 0.454 | 0.751 | no (41% noise) |
| DBSCAN | optimized | eps=2.72, min_samples=10 | 2 | 0.560 | 0.710 | yes (0.4% noise) |
| GMM | baseline | 8, full | 8 | 0.108 | 2.988 | no (0.7% cluster) |
| GMM | optimized | 9, spherical | 9 | 0.155 | 1.537 | yes |

Figures: `clustering_pca_2d_all.png` (all optimized solutions in the same PCA 2-D space), `agglomerative_dendrogram.png`, `dbscan_k_distance.png`. Full grids: `tables/cluster_grid_*.csv`. Agreement (Adjusted Rand Index): Agglomerative ↔ DBSCAN 0.89, K-Means ↔ GMM 0.34, density/hierarchical ↔ K-Means < 0.02.

![Optimized clusters in PCA space](../outputs/figures/clustering_pca_2d_all.png)

![Dendrogram](../outputs/figures/agglomerative_dendrogram.png)

**Interpretation.**
* **Agglomerative and DBSCAN find the same "structure"**: about 1.5% complementary/zero-price bookings (ADR = 0 → log1p(ADR) far from everyone else) vs. everything else. Their high Silhouette (0.53–0.56) comes from this one well-separated group, not from a useful segmentation. The rest of the data is one dense, continuous cloud, so density- and linkage-based methods have nothing else to separate. Average/single linkage only isolated a few points and were rejected by the 1% rule.
* **K-Means (k = 6) gives the most useful segmentation** and is the deployed clustering model (`artifacts/clustering_kmeans.joblib`; `predict` also reports the segment of a booking). Silhouette ≈ 0.16 means the segments overlap, as expected for continuous booking behaviour.

| Cluster | Share | Median lead time | Nights | Median ADR | Typical segment | Description | Cancel rate (post hoc) |
|---|---|---|---|---|---|---|---|
| 3 | 31% | 164 d | 2 | 90 | Groups | Early group/tour-operator bookings, almost no special requests | **65%** |
| 5 | 31% | 79 d | 4 | 110 | Online TA | Online couples, longer stays, ~1 special request | 35% |
| 0 | 16% | 7 d | 1 | 98 | Online TA | Last-minute short stays (8% repeated guests) | 21% |
| 2 | 14% | 44 d | 2 | 95 | Online TA | Mid-lead online short stays | 34% |
| 1 | 6.5% | 65 d | 3 | 148 | Online TA | Families with children – most expensive | 35% |
| 4 | 1.4% | 3 d | 1 | 0 | Complementary | Free stays, 31% repeated guests | 12% |

* **GMM (9 spherical components)** agrees partly with K-Means (ARI 0.34) and splits the large segments further. It isolates a segment of 11% *Groups / Non Refund / lead time 247 days* bookings with a **99.9%** post-hoc cancel rate. This is the same Non Refund artefact seen in Task B, found here without any label.
* The cancellation rate was attached only *after* clustering. It ranges from 12% to 65% between K-Means segments, so booking-time behaviour carries real information about risk, consistent with Task B.

---

## 8. Hyperparameter optimisation and model comparison – summary

| Task | Optimizer | Metric | Candidates | Selected | Baseline → tuned (CV) |
|---|---|---|---|---|---|
| Regression | RandomizedSearchCV (5 time-series folds) | RMSE | 12 per model × 4 models | XGBoost (tuned) | RMSE 21.98 → 21.00 |
| Classification | RandomizedSearchCV (5 time-series folds) | PR-AUC | 12 per model × 4 models | Random Forest (tuned), threshold 0.36 | PR-AUC 0.824 → 0.845 |
| Clustering | Grid search | Silhouette + Davies–Bouldin ranks (validity rules) | 18 / 36 / 24 / 36 configs | K-Means k=6 for interpretation and deployment | see Section 7 |

The protocol is the same for every model: the same cleaned data, split, folds, preprocessing and metrics. Training time is recorded (`Fit_time_s`, `Search time (s)`). Best configurations are stored in `outputs/tuning/*.json`.

---

## 9. Leakage audit

### 9.1 Regression (ADR at booking time)

| Column | Decision | Reason |
|---|---|---|
| IsCanceled, ReservationStatus, ReservationStatusDate | excluded | Outcome of the booking, known only after arrival/cancellation. |
| AssignedRoomType | excluded | Decided at check-in. The price follows the *reserved* room; the assigned room can be an upgrade. |
| BookingChanges | excluded | Final count of amendments up to check-in/cancellation; at booking time it is 0. |
| RequiredCarParkingSpaces | excluded | Recorded at arrival (all bookings with parking > 0 were not canceled). |
| Country | **excluded (new)** | Nationality is often confirmed at check-in; the stored value is not the booking-time value. |
| Arrival date parts, LeadTime, stay length, guests, meal, segment, channel, reserved room, deposit, customer type, agent, company, previous bookings, waiting-list days | used | All are fixed when the booking/quote is made. |
| TotalOfSpecialRequests, DaysInWaitingList | used, residual risk | Usually given at booking/confirmation, but requests can be added later. Low risk; documented. |

Indirect risks: (a) the upward price trend means random CV would let the model see future prices. We use temporal splits only. (b) Duplicate group rows could appear in both train and validation; with date-based folds this only happens at a fold boundary.

### 9.2 Classification (IsCanceled at booking time)

All exclusions of 9.1 apply, with the measured evidence from Milestone 1: ReservationStatus is 1:1 with the target; AssignedRoomType ≠ ReservedRoomType → 5.9% vs 45.3% cancel rate; parking > 0 → 0% cancel; BookingChanges → 16.5% vs 45.5%; Country = PRT → 65% vs 27%. Adding Country alone raised RF ROC-AUC from 0.847 to 0.894.
Kept but checked: **ADR** (the quoted price, known at booking; removing it changes CV PR-AUC by < 0.001, so there is no hidden reliance) and **DepositType** (known at booking; removing it costs 0.033 PR-AUC; the Non Refund ≈ 99% canceled pattern is a data-recording artefact that a real deployment should re-check).
The decision threshold was chosen on out-of-fold training-period predictions, not on the test set.

### 9.3 Clustering

Excluded: IsCanceled, ReservationStatus(Date) (outcomes; clusters would become "canceled vs not"), AssignedRoomType, BookingChanges, RequiredCarParkingSpaces (post-booking, strongly tied to the outcome), Country (check-in proxy for the outcome), Agent/Company (high-cardinality IDs), arrival dates (calendar groups, not customer types). Hyperparameters are chosen with Silhouette/Davies–Bouldin only. IsCanceled is joined to the profiles after fitting, purely for description.

### 9.4 How the steps are separated

* **Preprocessing / feature engineering:** imputation, scaling and one-hot encoding are inside `Pipeline`s and refitted in every CV fold and on the training period only. Engineered features use only the same row.
* **Dimensionality reduction:** PCA/LDA are pipeline steps, so they are refitted inside each fold. The explained-variance curve used to pick k is computed on the training period only.
* **Tuning:** `RandomizedSearchCV` uses only the training period's time-series folds (`refit=False`). The decision threshold uses out-of-fold training-period predictions.
* **Final evaluation:** every configuration is refitted on the full training period and scored once on the 2017-05-01 → 2017-08-31 test set, *after* selection. Test results never feed back into any choice.
* **Inference:** `predict` loads saved pipelines; input defaults come from the training period. If ADR is not given for the cancellation model, the ADR regression model's estimate is used instead of an actual price.
* `python -m pytest` (17 tests) checks that no excluded column is a feature, that train is before test, that every CV fold validates on later rows, that PCA/LDA sit after preprocessing in the pipeline, the clustering validity rules, and that saved pipelines predict without retraining.

---

## 10. Final model selection

| Task | Deployed model | Selection criterion | CV | Test |
|---|---|---|---|---|
| ADR regression | XGBoost (tuned) | lowest CV RMSE | MAE 14.87, RMSE 21.00, R² 0.638 | MAE 17.13, RMSE 23.64, R² 0.665 |
| IsCanceled | Random Forest (tuned), threshold 0.36 | highest CV PR-AUC; threshold = max CV F1 | PR-AUC 0.845, ROC-AUC 0.854 | PR-AUC 0.817, ROC-AUC 0.832; F1 0.710, Recall 0.812 at 0.36 |
| Segments | K-Means, k = 6 | Silhouette + DB ranks, interpretability, can assign new bookings | Silhouette 0.165, DB 1.52 | – |

**Limitations.** ADR keeps rising over time, so the regression model underestimates new seasons; in production it should be retrained regularly. The H2 data come from one hotel in 2015–2017, and some fields (Country, DepositType) have recording quirks.

---

## 11. Reproduction

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # Python 3.12+, exact versions used for this report
# (Python 3.10/3.11: requirements-compat.txt; same model choices, slightly different numbers)
# put H2.csv in data/ (https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv)

python main.py run-all               # everything below in one go (~25 min on 4 CPU cores)

python main.py analyze               # data checks + EDA
python main.py baseline --task all   # untuned CV results
python main.py tune --task all --model all
python main.py evaluate --task all   # comparison, selection, test set, saves artifacts/
python main.py pca                   # PCA / LDA experiments
python main.py cluster --algorithm all
python main.py results                # show all saved tables
python main.py predict --input examples/booking.json
python main.py predict --interactive
python -m pytest
```

Artifacts (`artifacts/*.joblib`, `*_meta.json`, `input_schema.json`) are not part of the ZIP and are regenerated by `evaluate` and `cluster`.
