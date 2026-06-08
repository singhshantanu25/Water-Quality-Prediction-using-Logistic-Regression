# Water Quality Prediction

Binary classification to predict whether water is safe for human consumption based on physicochemical properties. Built with scikit-learn using L2-regularized Logistic Regression.

---

## Problem Statement

Access to safe drinking water is a global health priority. Manually testing water samples at scale is expensive and slow. This project explores whether a machine learning model can predict water potability from measurable chemical features, enabling faster screening.

---

## Dataset

**Source:** [Kaggle — Water Quality](https://www.kaggle.com/datasets/mssmartypants/water-quality)  
**File:** `waterQuality1.csv`  
**Rows:** 7,999 samples (3 corrupted rows dropped during preprocessing)  
**Target:** `is_safe` (0 = Not Safe, 1 = Safe)

**Features:**

| Feature | Description |
|---|---|
| aluminium | Aluminium concentration |
| ammonia | Ammonia concentration |
| arsenic | Arsenic concentration |
| barium | Barium concentration |
| cadmium | Cadmium concentration |
| chloramine | Chloramine concentration |
| chromium | Chromium concentration |
| copper | Copper concentration |
| flouride | Fluoride concentration |
| bacteria | Bacteria presence |
| viruses | Virus presence |
| lead | Lead concentration |
| nitrates | Nitrate concentration |
| nitrites | Nitrite concentration |
| mercury | Mercury concentration |
| perchlorate | Perchlorate concentration |
| radium | Radium concentration |
| selenium | Selenium concentration |
| silver | Silver concentration |
| uranium | Uranium concentration |
| is_safe | Target label |

---

## Approach

1. Loaded and inspected the dataset for missing values, corrupted rows, and class imbalance
2. Dropped 3 rows where `is_safe` contained the invalid value `#NUM!`
3. Converted string columns to numeric and applied standard preprocessing
4. Used `StandardScaler` to normalize features before training
5. Trained L2-regularized Logistic Regression (`lbfgs` solver)
6. Evaluated with accuracy, ROC-AUC, log-loss, and a classification report
7. Visualized results with 4 plots: confusion matrix, ROC curve, feature coefficients, and probability distributions

---

## Results

| Metric | Score |
|---|---|
| Test Accuracy | 90.87% |
| ROC-AUC | 0.8327 |
| Log-Loss | 0.2620 |
| 5-Fold CV ROC-AUC | 0.6731 ± 0.2025 |

### Classification Report

|              | Precision | Recall | F1-Score | Support |
|--------------|-----------|--------|----------|---------|
| Not Safe     | 0.92      | 0.98   | 0.95     | 1418    |
| Safe         | 0.71      | 0.33   | 0.45     | 182     |
| **Accuracy** |           |        | **0.91** | 1600    |
| Macro Avg    | 0.82      | 0.66   | 0.70     | 1600    |
| Weighted Avg | 0.90      | 0.91   | 0.89     | 1600    |

---

## Visualizations

![Results](results.png)

The probability distribution plot shows meaningful class separation, though the Safe class recall of 0.33 reflects the challenge posed by significant class imbalance in the dataset (7,084 Not Safe vs 912 Safe samples).

---

## How to Run

**Clone the repo:**
```bash
git clone https://github.com/YOUR_USERNAME/water-quality-prediction.git
cd water-quality-prediction
```

**Install dependencies:**
```bash
pip install -r requirements.txt
```

**Run the script:**
```bash
python water_quality_prediction.py
```

Or open the notebook:
```bash
jupyter notebook water_quality_prediction.ipynb
```

Place `waterQuality1.csv` in the same directory before running.

---

## Project Structure

```
water-quality-prediction/
├── water_quality_prediction.py     # Main script
├── water_quality_prediction.ipynb  # Jupyter notebook (with EDA)
├── requirements.txt
├── results.png                     # Output plots
└── README.md
```

---

## Libraries Used

- Python 3.10+
- pandas, NumPy
- scikit-learn
- Matplotlib

---

## What I Learned

The model achieves 90.87% accuracy and 0.8327 AUC, but the low recall on the Safe class (0.33) highlights the impact of class imbalance. The high CV variance (±0.2025) also suggests the model is sensitive to how the data is split. Tree-based models like Random Forest or XGBoost would likely handle the imbalance and feature interactions better. Future work includes applying `class_weight='balanced'`, SMOTE oversampling, and experimenting with non-linear models.
