# Retail Demand Forecasting - Mini Production ML System

This repository contains an end-to-end production machine learning system for predicting retail demand (Units Sold) across multiple stores and products.

## Project Structure
* `data/`: Contains training, validation, test splits, and batch predictions.
* `artifacts/`: Contains the serialized XGBoost pipeline and evaluation plots.
* `src/`: Core pipeline scripts (`data_pipeline.py`, `train.py`, `evaluate.py`).
* `serving/`: Production inference scripts (`predict_batch.py`).

## 1. Environment Setup
To run this system locally, it is recommended to use a Python 3.10+ virtual environment.
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
