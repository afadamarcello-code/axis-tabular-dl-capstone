"""Split the AXIS capstone notebooks into the brief's phase files.

Every code cell keeps its stored outputs; nothing is re-run. Each split file
gets a header markdown (phase, prerequisite, takeaway) and the "## Step N"
notes that were missing from the original.

Usage: python3 split_notebooks.py <source.ipynb> <dataset-letter>
       dataset-letter is A (stroke) or B (used cars)
"""

import json
import sys
import uuid

IMPORTS_CELL = 0  # the cell that carries the imports


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").split("\n")][:-1]
        + [text.strip("\n").split("\n")[-1]],
    }


def load(path: str) -> dict:
    with open(path) as fh:
        return json.load(fh)


def verify(original: dict, split: dict, indices: list) -> bool:
    """Every code cell in the split must carry the original's outputs verbatim."""
    code_cells = [c for c in split["cells"] if c["cell_type"] == "code"]
    originals = [original["cells"][i] for i in indices if original["cells"][i]["cell_type"] == "code"]
    if len(code_cells) != len(originals):
        return False
    for got, want in zip(code_cells, originals):
        if got["source"] != want["source"]:
            return False
        if got.get("outputs") != want.get("outputs"):
            return False
        if got.get("execution_count") != want.get("execution_count"):
            return False
    return True


def build(original: dict, header: str, notes: dict, indices: list) -> dict:
    cells = [md(header)]
    for i in indices:
        if i in notes:
            cells.append(md(notes[i]))
        cells.append(json.loads(json.dumps(original["cells"][i])))
    return {
        "cells": cells,
        "metadata": original.get("metadata", {}),
        "nbformat": original.get("nbformat", 4),
        "nbformat_minor": original.get("nbformat_minor", 5),
    }


STROKE_HEADERS = {
    "01_eda_dataset_A": """
# Phase 1 — Diagnostic EDA, Dataset A (stroke)

Part of the AXIS Applied ML & Deep Learning capstone. Dataset A is the imbalanced stroke classification problem.

**Runs first.** No earlier notebook.

**What to take from it:** the target is 4,861 no-stroke against 249 stroke (4.87%), and that one ratio decides everything downstream — the stratified split, the balanced class weights, and why accuracy is not the metric. The three clinical numerics are the only continuous features and they sit on very different scales.

Imports are repeated at the top of every phase notebook so each file runs on its own. This file is a cell-for-cell split of `00_full_pipeline.ipynb`; the stored outputs are that run's outputs.
""",
    "02_pipeline_dataset_A": """
# Phase 2 — Domain-aware preprocessing and leakage-free pipeline, Dataset A (stroke)

**Runs after `01_eda_dataset_A.ipynb`** — it expects the frame loaded there.

**What to take from it:** the stratified 70/15/15 split happens before any fill, the KNN imputer and both encoders are fitted on the training partition only, and the balanced class weights (0.526 for no-stroke, 10.28 for stroke) are what stop the network from predicting "no stroke" for everyone.
""",
    "03_deep_learning_dataset_A": """
# Phase 3 — Keras Functional network, training and evaluation, Dataset A (stroke)

**Runs after `02_pipeline_dataset_A.ipynb`** — it expects `X_train_p`, `X_val_p`, `X_test_p`, `y_train`, `y_val`, `y_test` and `class_w`.

**What to take from it:** a 9,025-parameter Functional-API network with one projected skip connection catches 31 of 38 strokes (recall 0.82) at precision 0.13. The unweighted Random Forest baseline scores 0.95 accuracy and catches none of them. The lower accuracy is the better model, and that is the whole lesson of this dataset.
""",
}

STROKE_NOTES = {
    1: """
## Step 1 — Load the data

**What we did:** loaded `healthcare-dataset-stroke-data.csv` (5,110 patients, 12 columns) and looked at the first rows.

**Findings:** the frame is 12 columns wide — `id`, `gender`, `age`, `hypertension`, `heart_disease`, `ever_married`, `work_type`, `Residence_type`, `avg_glucose_level`, `bmi`, `smoking_status`, `stroke`. `id` is a row key, not a feature. `bmi` is visibly missing for some patients even in the first five rows.
""",
    2: """
## Step 2 — Look at the target before anything else

**What we did:** `value_counts()` on `stroke`.

**Findings:** 4,861 no-stroke against 249 stroke — **4.87% positives**. A constant "no stroke" prediction scores 95.1% accuracy and catches none of the 249. Every decision after this point comes from this number.
""",
    3: """
## Step 3 — Clinical distributions

**What we did:** histograms of `age`, `avg_glucose_level` and `bmi`.

**Findings:** `age` runs from children to elderly with most mass between 40 and 80; `avg_glucose_level` is right-skewed with a tail past 250 mg/dL, which is a real diabetic crisis value and is not trimmed; `bmi` is roughly normal with a hole where values are missing. Glucose (~100) and BMI (~28) sit on different scales, which is why the numeric block gets scaled.
""",
    5: """
## Step 4 — Split first, stratified

**What we did:** dropped `id` and `stroke` into `X` and `y`, then split 70/15/15 with `stratify=y`.

**Findings:** 3,577 train / 766 validation / 767 test, with the 4.87% stroke share preserved in each split. At this ratio an unstratified split can leave the test set with a handful of positives and every metric becomes noise.
""",
    6: """
## Step 5 — Impute, encode, weight the classes

**What we did:**
1. `KNNImputer(n_neighbors=5, weights='distance')` over `age`, `hypertension`, `heart_disease`, `bmi`, `avg_glucose_level`, fitted on `X_train` and applied to validation and test.
2. One `ColumnTransformer`: `RobustScaler` on the three numerics, `OneHotEncoder(drop='first', handle_unknown='ignore')` on the five categoricals, the two binary flags passed through.
3. `compute_class_weight('balanced')` on the training target.

**Findings:** 16 features out of the transformer. Class weights are **0.526 (no stroke) and 10.28 (stroke)** — the minority class is weighted about 20x the majority, which is what makes the network look at it. KNN rather than a column mean because BMI depends on age and comorbidity: a global mean puts an adult BMI on a child. The imputer is fitted on train only, so validation and test never influence a filled value.
""",
    7: """
## Step 6 — The network

**What we did:** Keras Functional API model — Dense 64 → BatchNorm → Dropout 0.3, Dense 64 → BatchNorm → Dropout 0.3, a projected skip connection from the input (`Dense(64, use_bias=False)`) added to that block, Dense 32 → BatchNorm → Dropout 0.3, sigmoid output. L2(0.001) on every dense layer.

**Findings:** **9,025 parameters (8,705 trainable)** on 16 inputs — deliberately small, because 3,577 training rows and 174 positive cases will not support anything larger. The skip connection gives the gradient a direct path back to the input.
""",
    8: """
## Step 7 — Metrics that survive imbalance

**What we did:** compiled with Adam at 1e-3 and binary cross-entropy, tracking accuracy, ROC-AUC, PR-AUC, precision and recall.

**Findings:** accuracy is tracked only as a sanity check. At 4.87% positives, high accuracy is exactly what a useless model looks like — see the baseline in Step 12.
""",
    9: """
## Step 8 — Callbacks

**What we did:** `EarlyStopping(patience=10, restore_best_weights=True)`, `ReduceLROnPlateau(factor=0.5, patience=5)` and `ModelCheckpoint` on `val_loss`.

**Findings:** with this much class weighting the validation loss is noisy, so weight restoration matters — the last epoch is not the best epoch.
""",
    10: """
## Step 9 — Training

**What we did:** `fit` with the balanced class weights, 100 epochs maximum, the full callback stack.

**Findings:** the model moves fast and then flattens. Epoch 1: `val_loss` 0.7224, `val_roc_auc` 0.7646, `val_pr_auc` 0.1693, `val_recall` 0.4865. Epoch 2: `val_loss` 0.6249, `val_roc_auc` 0.7963, `val_pr_auc` 0.2030, `val_recall` 0.5405. After that the curve is flat — the data, not the optimizer, is the limit.
""",
    11: """
## Step 10 — Predictions

**What we did:** predicted probabilities on validation and test, then thresholded the test set at 0.5.

**Findings:** the probabilities spread across the range rather than piling at 0 and 1, which is what a 4.87% base rate should produce. The 0.5 threshold is a default, not a tuned value.
""",
    12: """
## Step 11 — Test results

**What we did:** classification report and confusion matrix on the 767 held-out patients.

**Findings:** **31 of 38 strokes caught (recall 0.82) at precision 0.13, with 212 false positives among 729 healthy patients.** No-stroke precision 0.99, recall 0.71. Macro F1 0.52, weighted F1 0.80, accuracy 0.72. One real case caught per roughly seven false alarms — the right trade for a screening step, the wrong one for a diagnosis.
""",
    13: """
## Step 12 — The baseline trap

**What we did:** `RandomForestClassifier(n_estimators=200)` on the identical preprocessed matrices, no class weighting, then the same report.

**Findings:** accuracy **0.95** with stroke precision, recall and F1 all **0.00**. It predicts "no stroke" for every patient. That is the highest accuracy in the project and the least useful model in it — which is why the network's 0.72 is the better result.
""",
}

STROKE_GROUPS = {
    "01_eda_dataset_A": [IMPORTS_CELL, 1, 2, 3, 4],
    "02_pipeline_dataset_A": [IMPORTS_CELL, 5, 6],
    "03_deep_learning_dataset_A": [IMPORTS_CELL, 7, 8, 9, 10, 11, 12, 13],
}


USED_CARS_HEADERS = {
    "04_eda_dataset_B": """
# Phase 4 — Diagnostic EDA, Dataset B (Craigslist used cars)

Part of the AXIS Applied ML & Deep Learning capstone. Dataset B is the regression problem: predict a used car's asking price from its listing attributes.

**Runs first among the dataset B notebooks.** No earlier notebook.

**What to take from it:** 426,880 raw listings become 360,848 once impossible values are gone, the target is skewed (1.291) and near-symmetric in log space (-0.745), and the missingness is not random: a missing `cylinders` value is usually an electric car, which is why a global fill would be wrong.

Imports are repeated at the top of every phase notebook so each file runs on its own. This file is a cell-for-cell split of `00_full_pipeline_used_cars.ipynb`; the stored outputs are that run's outputs.
""",
    "05_pipeline_dataset_B": """
# Phase 5 — Domain-aware imputation and encoding pipeline, Dataset B (used cars)

**Runs after `04_eda_dataset_B.ipynb`** — it expects the filtered frame from that notebook.

**What to take from it:** the 70/15/15 split happens before any fill, the fuel and cylinders cascade is built from the training partition only, and one `ColumnTransformer` turns the remaining columns into 34 features with RobustScaler, one-hot for the low-cardinality columns and target encoding for the high-cardinality ones.
""",
    "06_deep_learning_dataset_B": """
# Phase 6 — Tabular ResNet, training and evaluation, Dataset B (used cars)

**Runs after `05_pipeline_dataset_B.ipynb`** — it expects `X_train_p`, `X_val_p`, `X_test_p`, `y_train`, `y_val` and `y_test`.

**What to take from it:** a 60,289-parameter residual network trained on the log target reaches RMSE $6,942 and R² 0.773 on the untouched test split, and a plain LightGBM on the same 34 features beats it on every metric (RMSE $6,604, R² 0.7946). The network did not win, and saying so is the point.
""",
}

USED_CARS_NOTES = {
    1: """
## Step 1 — Load the data

**What we did:** read `vehicles.csv` from the Craigslist dataset with 13 text columns cast to `category`, then dropped `id`, `url`, `region_url`, `image_url` and `description`.

**Findings:** 426,880 rows and 21 columns left after the drop. The raw ranges are impossible: `price` mean 75,199 with a maximum of 3.74e9, `year` starting at 1900, `odometer` reaching 10,000,000. `county` is empty in every row.
""",
    3: """
## Step 2 — Missingness in the raw frame

**What we did:** ranked every column by missing count before touching anything.

**Findings:** `county` is missing in all 426,880 rows, `size` in 72%, `cylinders` in 42%, `condition` in 38%, `drive` in 30%, `paint_color` in 29%, `type` in 21%. Nothing is filled yet: the mechanism comes before the fill.
""",
    5: """
## Step 3 — Domain filtering and feature engineering

**What we did:** dropped `county`, `posting_date` and `VIN`, then kept only rows a real vehicle can sit in: price 500 to 120,000, year 1995 to 2024, odometer up to 350,000 or missing, latitude 24 to 50, longitude -125 to -65. Then added `vehicle_age = 2024 - year` and `miles_per_year = odometer / (vehicle_age + 1)`.

**Findings:** 360,848 rows kept out of 426,880, so 66,032 dropped. The bounds are not arbitrary: the data itself shows a maximum price of 3.74e9, a minimum year of 1900, a minimum latitude of -84.1 and a maximum longitude of 173.9, none of which is a US car listing. `miles_per_year` is the feature that puts a 2013 car with 128,000 miles next to a 2020 car with 19,160 miles on the same scale.
""",
    6: """
## Step 4 — Target transform

**What we did:** `log_price = log1p(price)` and compared skew before and after.

**Findings:** skew fell from 1.291 to -0.745. Training on the log target makes the loss weight relative error, so a $2,000 miss on a $5,000 car costs more than the same miss on a $50,000 car.
""",
    7: """
## Step 5 — Collinearity check

**What we did:** correlation matrix on the numeric block.

**Findings:** `year` and `vehicle_age` are the same column twice (r = -1.00) and `odometer` and `miles_per_year` correlate at 0.79. `year` and `odometer` are dropped before the model so the network does not get two versions of one signal.
""",
    9: """
## Step 6 — Missingness mechanism

**What we did:** missingno heatmap for the pattern, then group-by tests on the two columns that matter.

**Findings:** `cylinders` missingness depends on fuel: electric 81.7%, other 79.0%, diesel 44.9%, hybrid 43.3%, gas 37.6%. That is MAR, the hole is explained by an observed column. `odometer` missingness is flat across year bands (0.003 to 0.007), so it behaves like MCAR. A global mode fill would put six cylinders into an electric car, which is why Step 7 uses a cascade instead.
""",
    12: """
## Step 7 — Split first, then impute in tiers

**What we did:** 70/15/15 split before any imputation, then a three-tier cascade built only from `X_train`: `fuel` by (manufacturer, model), then manufacturer, then global mode; `cylinders` 0 for electric then the same cascade; `odometer` median by (year, type), then year, then global median. The tables are then applied to validation and test.

**Findings:** 252,593 train, 54,127 validation and 54,128 test rows. Zero missing values left in `fuel`, `cylinders`, `odometer` and the rebuilt `miles_per_year` in all three splits. Validation and test never contribute to a fill value, so nothing leaks backwards from the test set.
""",
    14: """
## Step 8 — Categorical cleanup

**What we did:** dropped `size`, `region`, `model`, `lat`, `long`, `odometer`, `year` and `year_band`, then gave the remaining sparse columns an explicit `unknown` level instead of inventing a value.

**Findings:** before this step `size` was still 72% missing, `condition` 37.6%, `drive` 30.3%, `paint_color` 28.8%, `type` 20.8%. That is too much to impute honestly, so `unknown` is the honest label. After it, all three splits report 0 missing cells.
""",
    17: """
## Step 9 — Encoding pipeline

**What we did:** one `ColumnTransformer`: `RobustScaler` on `cylinders`, `vehicle_age` and `miles_per_year`; `OneHotEncoder` on the five low-cardinality columns (fuel 5, transmission 4, drive 4, condition 7, title_status 7); `TargetEncoder(smooth=50)` on `paint_color` (13), `type` (14), `manufacturer` (42) and `state` (51). Fitted on train, applied to validation and test.

**Findings:** 34 features out, with shapes (252593, 34), (54127, 34) and (54128, 34). Robust scaling because the numeric block still carries outliers after filtering, and target encoding for the high-cardinality columns because one-hot would add around 120 mostly empty columns.
""",
    18: """
## Step 10 — The Tabular ResNet

**What we did:** a Keras Functional model, no `Sequential`: input projection to 128 with BatchNorm and swish, a residual block at 128 with a skip connection, a second block bottlenecked to 64 with a projected shortcut, then a linear head. L2(1e-4) on every dense layer, Dropout 0.3 then 0.2, every layer named.

**Findings:** 60,289 parameters, of which 59,265 are trainable and 1,024 are BatchNorm statistics, on 34 inputs. The skip connections are there because the plain stack stopped improving after a few epochs; with them the loss kept moving.
""",
    19: """
## Step 11 — Training

**What we did:** Adam at 1e-3 with MSE loss and MAE tracked, `EarlyStopping(patience=10, restore_best_weights=True)`, `ReduceLROnPlateau(factor=0.5, patience=5)` and `ModelCheckpoint` on `val_loss`, 100 epochs maximum.

**Findings:** it ran 93 epochs and stopped, and the best validation loss was 0.20593 at epoch 83, whose weights were restored. The scheduler had cut the learning rate to 3.91e-06 by the last epoch, and the final reduction to 1.95e-06 landed as early stopping fired. About 41 minutes on two T4 GPUs.
""",
    20: """
## Step 12 — Convergence

**What we did:** plotted training and validation loss per epoch.

**Findings:** the two curves sit on top of each other for the last third of the run. There is no overfitting gap; the model simply stopped improving, which is why restoring the best weights mattered more than training longer.
""",
    21: """
## Step 13 — Test metrics

**What we did:** predicted on the untouched test split, converted back to dollars with `expm1`, and reported RMSE, MAE, MedAE and R² plus a residual plot.

**Findings:** RMSE $6,942.10, MAE $4,055.64, MedAE $2,353.87, R² 0.773. The median error is far below the mean error, so a handful of listings carry most of the error, and the residuals widen as the predicted price rises.
""",
    22: """
## Step 14 — LightGBM baseline

**What we did:** LightGBM (500 trees, learning rate 0.05) on the identical 34 preprocessed features.

**Findings:** RMSE $6,603.60, MAE $3,788.12, MedAE $2,167.35, R² 0.7946. It beats the network on every metric without any tuning.
""",
    23: """
## Step 15 — Side by side

**What we did:** put both models in one table on the same test rows.

**Findings:** the trees win: RMSE $6,603.60 against $6,942.10, MAE $3,788.12 against $4,055.64, MedAE $2,167.35 against $2,353.87, R² 0.7946 against 0.773. On a tabular problem this size that is the expected result, and the honest conclusion is that the deep model was the exercise and LightGBM is what I would ship.
""",
}

USED_CARS_GROUPS = {
    "04_eda_dataset_B": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    "05_pipeline_dataset_B": [0, 1, 12, 13, 14, 15, 16, 17],
    "06_deep_learning_dataset_B": [0, 1, 18, 19, 20, 21, 22, 23],
}


DATASETS = {
    "A": (STROKE_GROUPS, STROKE_HEADERS, STROKE_NOTES),
    "B": (USED_CARS_GROUPS, USED_CARS_HEADERS, USED_CARS_NOTES),
}


def main() -> None:
    src, letter = sys.argv[1], sys.argv[2].upper()
    original = load(src)
    if letter not in DATASETS:
        raise SystemExit("dataset letter must be A (stroke) or B (used cars)")
    groups, headers, notes = DATASETS[letter]

    ok = True
    for name, indices in groups.items():
        split = build(original, headers[name], notes, indices)
        out = f"notebooks/{name}.ipynb"
        with open(out, "w") as fh:
            json.dump(split, fh, indent=1, ensure_ascii=False)
            fh.write("\n")
        good = verify(original, split, indices)
        ok = ok and good
        code = sum(1 for c in split["cells"] if c["cell_type"] == "code")
        mdc = sum(1 for c in split["cells"] if c["cell_type"] == "markdown")
        print(f"{out}: {code} code cells, {mdc} markdown, outputs identical={good}")
    print("ALL VERIFIED" if ok else "VERIFICATION FAILED")


if __name__ == "__main__":
    main()
