# Water Quality Prediction and Analysis

> Predict whether a water sample is potable (safe to drink) from 9 chemical and physical measurements, using Logistic Regression, Decision Tree and Random Forest classifiers.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/earlykisses/Water_Quality_Prediction/blob/main/Water_Quality_Prediction.ipynb)

**VOIS AICTE Batch 2 (2026–2027) – Major Project**

---

## Why This Project

Water quality depends on many measurements working together. A raw spreadsheet does not show how they relate to potability. The data also has missing values and uneven class counts. This project cleans and prepares the dataset, trains three classification models and compares how well they predict the `Potability` label.

> ⚠️ **Not a safety test.** Predictions from this project are a data-driven screening aid only. They **cannot replace official laboratory water testing**.

## Dataset

**File:** `water_potability.csv` (3,276 samples, 10 columns)

| Column | Description |
|---|---|
| `ph` | pH of the water |
| `Hardness` | Water hardness |
| `Solids` | Total dissolved solids |
| `Chloramines` | Chloramines level |
| `Sulfate` | Sulfate level |
| `Conductivity` | Electrical conductivity |
| `Organic_carbon` | Organic carbon level |
| `Trihalomethanes` | Trihalomethanes level |
| `Turbidity` | Turbidity (cloudiness) |
| `Potability` | **Target:** `0` = non-potable, `1` = potable |

**Data quality at a glance**

- **Missing values:** `ph` 491 (15.0%), `Sulfate` 781 (23.8%), `Trihalomethanes` 162 (4.9%)
- **Duplicates:** 0
- **Class balance:** non-potable 1,998 (61.0%), potable 1,278 (39.0%)

## Quick Start

The notebook is built for **Google Colab**, so you don't need to install anything.

1. Click the **Open in Colab** badge above, or upload `Water_Quality_Prediction.ipynb` in [Colab](https://colab.research.google.com/) with **File → Upload notebook**.
2. Select **Runtime → Run all**.
3. When the upload prompt appears in section 2, choose `water_potability.csv`.

The whole notebook runs in about a minute.

### Running locally (optional)

**Prerequisites:** Python 3.9+ and Jupyter.

```bash
pip install pandas numpy matplotlib scikit-learn joblib jupyter
```

The notebook uses `google.colab.files.upload()` to load the CSV. To run it locally, put `water_potability.csv` next to the notebook and delete these two lines in section 2:

```python
from google.colab import files
uploaded = files.upload()   # choose water_potability.csv
```

## Project Workflow

The notebook follows these steps in order:

1. **Explore:** rows, columns, data types, summary statistics, missing values, duplicates and class counts.
2. **Clean:** removes duplicate rows. Missing values are left for the pipeline (see step 4).
3. **Visualize:** class balance, distribution of each measurement, a correlation heatmap and box plots of each measurement by potability.
4. **Prepare:** an 80/20 train/test split, stratified so both sets keep the same class ratio.
5. **Train:** each model runs inside a scikit-learn `Pipeline`:

   | Model | Pipeline steps |
   |---|---|
   | Logistic Regression | median imputation → `StandardScaler` → model |
   | Decision Tree (`max_depth=6`) | median imputation → model |
   | Random Forest (300 trees) | median imputation → model |

   Each pipeline learns the imputation median **from the training set only**, so no information from the test set leaks into training. All models use `class_weight='balanced'` to account for the smaller potable class.
6. **Evaluate:** accuracy, precision, recall, F1-score, classification reports and confusion matrices.
7. **Interpret:** feature importance from the tree-based models.
8. **Test and save:** predicts one sample water reading and saves every model as a `.pkl` file.

## Results

Test set: 656 samples (400 non-potable, 256 potable).

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Logistic Regression | 0.5244 | 0.4146 | **0.5312** | **0.4658** |
| Decision Tree | 0.6387 | 0.5960 | 0.2305 | 0.3324 |
| Random Forest | **0.6738** | **0.6944** | 0.2930 | 0.4121 |

Precision, recall and F1 are reported for the potable class (`1`).

**Key findings**

- **Best F1-score: Logistic Regression (0.47).** It finds the most potable samples (136 of 256) but also gives 192 false "potable" results.
- **Best accuracy and precision: Random Forest (67% accuracy, 0.69 precision).** However, it misses 181 of 256 potable samples.
- **Accuracy is misleading on its own here.** Because the classes are uneven, a model can score high accuracy mostly by predicting "non-potable". This project uses F1-score to choose the best model.
- **Top features (Random Forest):** `ph` (0.130), `Sulfate` (0.126), `Hardness` (0.118). The importances are close together, so no single measurement dominates.
- **Weak signal in the data:** the strongest correlation between any two measurements is 0.17 (`Solids` and `Sulfate`), and no measurement correlates with `Potability` by more than 0.04. This limits how accurate any model can be on this dataset.

## Using a Saved Model

After you run the notebook, it saves these files in the working directory:

| File | Contents |
|---|---|
| `logistic_regression_model.pkl` | Logistic Regression pipeline |
| `decision_tree_model.pkl` | Decision Tree pipeline |
| `random_forest_model.pkl` | Random Forest pipeline |
| `best_model.pkl` | Model with the highest F1-score (Logistic Regression) |

Each file is a complete pipeline, so it handles missing values and scaling for you. Load one and predict on a new reading:

```python
import joblib
import pandas as pd

model = joblib.load('best_model.pkl')

sample = pd.DataFrame([{
    'ph': 7.0, 'Hardness': 200.0, 'Solids': 20000.0, 'Chloramines': 7.0,
    'Sulfate': 330.0, 'Conductivity': 420.0, 'Organic_carbon': 14.0,
    'Trihalomethanes': 66.0, 'Turbidity': 4.0
}])

print(model.predict(sample))        # [0]  -> non-potable
print(model.predict_proba(sample))  # [[0.504 0.496]]
```

The column names must match the dataset exactly. For this sample the model is unsure (probability 0.50 for each class), which shows why a model estimate is not a safety result.

## Limitations

- **Imputed values are estimates.** `ph`, `Sulfate` and `Trihalomethanes` have missing values that are filled with the median, which may not reflect the true measurement.
- **Uneven classes:** there are more non-potable samples than potable ones.
- **Weak relationships:** no single measurement clearly separates potable from non-potable water.
- **Missing context:** the dataset has no location, date, water source or biological contaminants (bacteria, viruses), all of which matter for real drinking-water safety.
- **Not lab proof:** never base a drinking decision on this model. Use official laboratory testing.

## Future Scope

- Tune the models with cross-validation and hyperparameter search to raise the F1-score.
- Try more models, such as Gradient Boosting or Support Vector Machines.
- Collect more samples, with location, date, water source and microbiological tests.
- Compare median imputation with KNN or iterative imputation.
- Build a simple app that takes a water reading and gives a screening result, always followed by laboratory testing.

## Tech Stack

| Tool | Used for |
|---|---|
| Python | Main language |
| Google Colab / Jupyter Notebook | Running and documenting the analysis |
| pandas, NumPy | Loading, inspecting and cleaning data |
| Matplotlib | Charts, heatmap and confusion matrices |
| scikit-learn | Pipelines, imputation, scaling, models and metrics |
| joblib | Saving trained models |

## Repository Structure

```
Water_Quality_Prediction/
├── Water_Quality_Prediction.ipynb   # Full analysis notebook
└── README.md                        # This file
```
