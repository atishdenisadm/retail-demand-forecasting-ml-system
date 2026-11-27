# Retail Demand Forecasting — Mini Production ML System

An end-to-end, batch-oriented production machine learning system for forecasting daily retail demand (`Units_Sold`) across multiple stores and products. Built with leak-free `scikit-learn` pipelines and `XGBoost` to move beyond notebook-based modeling into a reproducible, profiled, and monitored workflow.

---

## Model Performance & Profiling Summary

| Model | Preprocessing | Validation MAE | Validation WAPE | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Linear Regression (Baseline)** | `StandardScaler` + `OneHotEncoder` | 5.55 units | 22.15% | Baseline |
| **XGBoost Regressor** | `StandardScaler` + `OneHotEncoder` | **1.49 units** | **5.96%** | **Production** |

* **Serving Paradigm:** Batch Inference CLI (`serving/predict_batch.py`)
* **Empirical Throughput:** **2,705.55 records/second** (benchmarked on 3,133 unseen test records)
* **Leakage Safeguard:** Strict temporal split — Train (`2023–2025`, 18,752 rows), Validation (`Jan–Jun 2026`, 3,115 rows), Test (`Jul–Dec 2026`, 3,133 rows)

---

## Visual Evaluation

### Actual vs. Predicted Units Sold (Validation Sample)
![Actual vs Predicted Units Sold](artifacts/actual_vs_predicted.png)

### Top 10 Drivers of Retail Demand (XGBoost Feature Importance)
![XGBoost Feature Importance](artifacts/feature_importance.png)

---

## Project Structure

```text
├── artifacts/
│   ├── actual_vs_predicted.png    # Validation tracking plot
│   ├── feature_importance.png     # Top 10 demand drivers
│   └── production_model.joblib    # Serialized preprocessor + XGBoost pipeline
├── data/
│   ├── retail_sales_forecast_dataset.csv
│   ├── train.csv / val.csv / test.csv
│   └── predictions.csv            # Batch inference output
├── serving/
│   └── predict_batch.py           # Decoupled batch scoring & throughput CLI
├── src/
│   ├── data_pipeline.py           # Global cleaning & temporal split
│   ├── train.py                   # Leak-free pipeline training & serialization
│   └── evaluate.py                # Plot generation & evaluation
├── README.md
└── requirements.txt               # Pinned dependencies
```

---

## 1. Environment Setup

Use Python 3.10+ inside an isolated virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Run the Training & Evaluation Pipeline

Execute the scripts in order to reproduce the temporal splits, trained model artifact, and evaluation plots:

```bash
# 1. Clean data and create leak-free temporal splits
python src/data_pipeline.py

# 2. Train baseline & XGBoost pipelines and export the champion model
python src/train.py

# 3. Generate Actual vs. Predicted and Feature Importance plots
python src/evaluate.py
```

## 3. Run Production Batch Inference

Score unseen future data and log empirical throughput:

```bash
python serving/predict_batch.py \
  --input data/test.csv \
  --output data/predictions.csv \
  --model artifacts/production_model.joblib
```

Predictions are clipped at `0` to enforce physical retail constraints and exported alongside `Store_ID`, `Product_ID`, and `Date`.

---

## Operational Monitoring & Fallback Strategy

* **Feature Drift:** Monitor Population Stability Index (PSI) on `Returns`, `Inventory_Level`, `Competitor_Price`, and `Customer_Footfall`; trigger automated retraining if **PSI > 0.2**.
* **System Alerts:** Trigger alerts if batch throughput drops below **1,000 records/second** or `NaN` predictions exceed **0.1%**.
* **Fallback Logic:** On artifact corruption or schema failure, gracefully degrade to a **T-7 seasonal heuristic** (prior week's actual `Units_Sold` per store-product pair).
