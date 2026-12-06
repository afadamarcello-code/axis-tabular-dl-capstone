# Advanced Tabular Deep Learning — AXIS Capstone

Two datasets, two problems, one rule that runs through both: the split happens before anything is fitted, and nothing from validation or test ever touches a fill value, a scaler or an encoder.

This is the capstone for the AXIS Applied ML & Deep Learning course. Both notebooks use the Keras Functional API — no `Sequential` — and both are benchmarked against a gradient-boosted or tree baseline on identical preprocessed data.

## What is here

| Notebooks | Dataset | Problem | Headline |
|---|---|---|---|
| `01_eda_dataset_A` · `02_pipeline_dataset_A` · `03_deep_learning_dataset_A` | Kaggle stroke prediction, 5,110 patients | Imbalanced binary classification (4.87% positives) | 31 of 38 strokes caught (recall 0.82) at precision 0.13; an unweighted Random Forest scores 0.95 accuracy and catches none |
| `04_eda_dataset_B` · `05_pipeline_dataset_B` · `06_deep_learning_dataset_B` | Kaggle Craigslist vehicles, 426,880 listings | Regression on listing price | Tabular ResNet test R² 0.773 (RMSE $6,942) against LightGBM 0.7946 (RMSE $6,604) |

Dataset A is the stroke data, dataset B is the used-car data.

### How the notebooks are organised

Each dataset was built in a single notebook and then split by phase into the three files the brief asks for, cell for cell. Every code cell keeps the outputs from the original run, so nothing in the phase notebooks is a re-run or a reconstruction. The dataset A notebook is kept as well, `notebooks/00_full_pipeline.ipynb`, so that analysis can be read end to end in one file; `01` to `03` are it split by phase. The dataset B notebook in a single file is public on Kaggle at [kaggle.com/code/ahmedfada/notebooked266458c4](https://www.kaggle.com/code/ahmedfada/notebooked266458c4), and `04` to `06` are it split by phase with the same stored outputs. Each phase notebook opens with a header saying which notebook has to run before it and what to take from it, and every step carries a `## Step N` note with what was done and what the run found.

## Dataset A — Stroke prediction

**Data.** 5,110 patients, 12 columns, 4,861 no-stroke against 249 stroke. A constant "no stroke" answer scores 95.1% accuracy, so accuracy is not a metric here.

**Approach.** Stratified 70/15/15 split (3,577 / 766 / 767) before anything else. `KNNImputer(k=5, weights='distance')` over age, hypertension, heart_disease, bmi and glucose, fitted on the training partition only. `RobustScaler` on the three numeric features, `OneHotEncoder(drop='first')` on the five categoricals, binaries passed through — 16 features. Balanced class weights (0.526 and 10.28) passed to `fit`. A Functional-API network with one projected skip connection, 9,025 parameters, L2(0.001), BatchNorm and Dropout 0.3, early stopping and LR scheduling.

**Results on the held-out test set** (767 patients, 38 of them stroke):

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| No stroke | 0.99 | 0.71 | 0.83 | 729 |
| Stroke | 0.13 | 0.82 | 0.22 | 38 |

31 of 38 strokes caught, 212 false alarms among 729 healthy patients. For a screening step that is the right trade; for a diagnosis it is not, and the 0.5 threshold should be tuned.

**The baseline.** `RandomForestClassifier(200 trees)` on the same matrices, without class weighting: accuracy 0.95, stroke precision, recall and F1 all 0.00. The highest accuracy in the project comes from the model that helps nobody, which is the point of the exercise.

## Dataset B — Used car price

**Data.** 426,880 Craigslist listings. After dropping `id`, `url`, `region_url`, `image_url` and `description`, and bounding price to 500–120,000, year to 1995–2023, odometer to 350,000 and coordinates to the US mainland, **360,848 rows** remain.

**Approach.** `log1p` on the target (skew 1.291 → -0.745), `vehicle_age` and `miles_per_year` engineered, `year` and `odometer` dropped after that because they are perfectly collinear with the derived features. Split 70/15/15 (252,593 / 54,127 / 54,128) before imputation. Three-tier cascade fill fitted on train only: fuel by (manufacturer, model) → manufacturer → global mode; cylinders 0 for electric, then the same cascade; odometer median by (year, type) → year → global. Robust scaling, one-hot for the low-cardinality columns, target encoding (smooth 50) for paint colour, state, type and manufacturer — 34 features. A Tabular ResNet with two residual blocks, BatchNorm, swish, Dropout and L2(1e-4).

**Results on the held-out test set** (54,128 rows):

| Metric | Tabular ResNet | LightGBM |
|---|---|---|
| RMSE | $6,942.10 | $6,603.60 |
| MAE | $4,055.64 | $3,788.12 |
| MedAE | $2,353.87 | $2,167.35 |
| R² | 0.773 | 0.7946 |

LightGBM wins on every metric. The network learned the structure with no manual interaction terms, but on tabular data at this size the trees handle the leftover noise better, and the write-up says so.

## What the pair shows

On the stroke data the neural network is the right model and the tree baseline is a trap. On the used-car data the opposite is true: the tree wins and the network is the honest second. Neither result was picked to flatter the architecture — both notebooks keep the numbers their runs produced, including the ones that go against the deep model.

## Repository layout

```
axis-tabular-dl-capstone/
├── notebooks/
│   ├── 00_full_pipeline.ipynb      # dataset A, the original single notebook
│   ├── 01_eda_dataset_A.ipynb
│   ├── 02_pipeline_dataset_A.ipynb
│   ├── 03_deep_learning_dataset_A.ipynb
│   ├── 04_eda_dataset_B.ipynb
│   ├── 05_pipeline_dataset_B.ipynb
│   └── 06_deep_learning_dataset_B.ipynb
├── src/                  # reusable preprocessing and model builders
├── reports/
├── split_notebooks.py    # the script that produced the phase notebooks from the two originals
├── requirements.txt
└── README.md
```

Data is not committed. Each notebook states the Kaggle dataset it needs and where it expects the file.

## How to run

```
pip install -r requirements.txt
```

- Stroke (dataset A): download `fedesoriano/stroke-prediction-dataset`, put `healthcare-dataset-stroke-data.csv` in `archive/` next to the notebook. Trains in about two minutes on CPU.
- Used cars (dataset B): download `austinreese/craigslist-carstrucks-data` (`vehicles.csv`) and point the first data cell at it. The recorded run took about 41 minutes on 2× T4.
- The phase notebooks expect the earlier phase's objects in memory, so run them in order (`01` → `02` → `03`, `04` → `05` → `06`), or read `00_full_pipeline.ipynb`, where dataset A is one continuous run.

## Limits

- The stroke EDA is histograms only: no missingness table, skewness coefficients, IQR profiling or VIF.
- The stroke test set has 38 positive cases, so every ratio there has wide uncertainty; the counts are reported alongside.
- The stroke Random Forest baseline is not class-weighted, so it is a weak benchmark by construction.
- The used-car notebook does not compute VIF, uses documented domain bounds instead of an IQR table, and does not fix a global seed.
- Exact dependency pins need to come from the environment the notebooks were run in.
