# Hotel Booking ML – CSE382 (Milestone 2, final)

End-to-end ML system on the City Hotel bookings (H2.csv), run from the command line:
- **Task A:** predict the average daily rate (ADR) when the booking is made.
- **Task B:** predict whether a booking will be canceled (IsCanceled) when it is made.
- **Task C:** find booking/customer segments with clustering (no outcome used).

Final report: [`reports/final_report.md`](reports/final_report.md) (Milestone 1 report: `reports/milestone1_progress_report.md`).

## Setup
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt          # Python 3.12+: exact versions, reproduces the report numbers
# pip install -r requirements-compat.txt # Python 3.10/3.11: works, numbers differ slightly
```
Download `H2.csv` into `data/` (not in the repo):
https://raw.githubusercontent.com/afaq-ahmad/Hotel-booking-demand-Case-Study/master/H2.csv

## Run
Everything at once (about 25 minutes on 4 CPU cores):
```bash
python main.py run-all
```
Or step by step:
```bash
python main.py analyze                       # data checks + EDA plots
python main.py baseline --task all           # untuned models, time-series CV
python main.py tune --task all --model all   # RandomizedSearchCV (train period only)
python main.py tune --task regression --model xgboost      # one model
python main.py evaluate --task all           # baseline vs tuned, selection, final test, saves artifacts/
python main.py train --task classification --model xgboost --config tuned   # fit + save one model
python main.py pca                           # PCA and LDA experiments
python main.py cluster --algorithm all       # kmeans | agglomerative | dbscan | gmm | all
python main.py results                       # show saved results (--section regression|classification|pca|clustering|data)
python main.py info                          # deployed models and artifacts
```
Predictions (load the saved artifacts, no retraining):
```bash
python main.py predict --input examples/booking.json            # ADR + cancellation + segment
python main.py predict --task classification --set LeadTime=300 --set DepositType="Non Refund"
python main.py predict --interactive                            # type the fields one by one
```
If ADR is not given, the cancellation model uses the ADR model's estimate.

## Web app (FastAPI)
The same predictions in a browser or over HTTP. `app.py` is a thin layer over
`src/inference.py` and the saved `artifacts/`; nothing is retrained.
```bash
# artifacts/ must exist first (see Notes): python main.py evaluate --task all && python main.py cluster
uvicorn app:app --reload
```
Then open http://127.0.0.1:8000 for the form, or http://127.0.0.1:8000/docs for the API docs.

| Endpoint | What it does |
|---|---|
| `GET /` | HTML form: enter a booking, get ADR, cancellation risk and segment |
| `POST /predict` | Booking as JSON → the three predictions (missing fields get training defaults) |
| `GET /schema` | Input fields, defaults and allowed category values |
| `GET /health` | Whether the artifacts are present |

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d @examples/booking.json
```

## Tests
```bash
python -m pytest     # leakage, temporal split, pipeline, clustering-rule and inference checks
```

## Project structure
```
main.py                   CLI (all commands above)
app.py                    FastAPI web app (form at /, POST /predict)
config.yaml               seed, split dates, CV, tuning budget, PCA variance, clustering rules, paths
src/config.py             reads config.yaml
src/data.py               load + clean the data
src/eda.py                data quality table + EDA plots
src/features.py           Task A features + leakage exclusions
src/pipeline.py           Task A preprocessing (impute, scale, one-hot)
src/models.py             Task A models + search spaces
src/classification.py     Task B features, exclusions, preprocessing, models + search spaces
src/split.py              temporal train/test split + TimeSeriesSplit CV
src/tasks.py              shared task definitions (metrics, selection rule)
src/tuning.py             RandomizedSearchCV, saves outputs/tuning/*.json
src/experiments.py        final comparison, selection, threshold, test evaluation, artifacts
src/dimred.py             PCA / LDA experiments
src/clustering.py         Task C features + preprocessing (Milestone 1 K-Means helpers)
src/cluster_compare.py    Task C: K-Means, Agglomerative, DBSCAN, GMM baseline vs optimized
src/cluster_silhouette.py Task C: per-cluster silhouette plot (Milestone 1)
src/inference.py          loads artifacts and predicts for a new booking
examples/booking.json     sample input for predict
tests/                    pytest checks
outputs/tables, figures   results (tuning/ = best configurations)
artifacts/                saved pipelines (generated, not committed / not in the ZIP)
reports/                  Milestone 1 progress report + final report
```

## Main results
| Task | Deployed model | Test result |
|---|---|---|
| ADR regression | XGBoost (tuned) | MAE 17.1, RMSE 23.6, R² 0.665 |
| IsCanceled | Random Forest (tuned), threshold 0.36 | ROC-AUC 0.832, PR-AUC 0.817, F1 0.710 |
| Segments | K-Means, k = 6 | Silhouette 0.165, Davies–Bouldin 1.52 |

## Notes
- Test set = arrivals from 2017-05-01. It is used only once, after model selection.
- Trained models are not in the ZIP. Run `python main.py evaluate --task all` and `python main.py cluster` to regenerate `artifacts/` before the demo.

## Team
| Name | Student ID | GitHub | Task |
|---|---|---|---|
| Mahmoud Mohamed Abdelsadek | 2400669 | Mahmoud-Elghopashy444 | Data, EDA, split, CLI app, submission |
| Mostafa Ahmed Mohamed | 2300389 | mostafatata1808-droid | Classification, model selection, threshold |
| Hazem Mohamed Mahmoud | 2400318 | hazemmhmd78-prog | PCA/LDA, leakage audit, tests |
| Youssef Mohamed Elkady | 2201500 | youssefmelkady | Regression, hyperparameter tuning |
| Karim Ashraf Abada | 2401337 | karim9116 | Clustering: Agglomerative, DBSCAN; inference |
| Mazen Ashraf Sobhy | 2400706 | mazenashraf547 | Clustering: features, K-Means, GMM, interpretation |

Repo: https://github.com/Mahmoud-Elghopashy444/hotel-ml-cse382
Submitted commit: `<fill in final commit SHA>`
