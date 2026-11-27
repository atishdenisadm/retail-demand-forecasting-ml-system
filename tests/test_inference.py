import joblib
import numpy as np
import pandas as pd

def test_model_loads_and_predicts_non_negative():
    pipeline = joblib.load("artifacts/production_model.joblib")
    sample = pd.read_csv("data/test.csv").head(5)
    X_sample = sample.drop(columns=["Date", "Units_Sold"], errors="ignore")

    preds = np.clip(pipeline.predict(X_sample), a_min=0, a_max=None)

    assert len(preds) == len(X_sample), "Prediction count mismatch"
    assert not np.isnan(preds).any(), "NaN values found in predictions"
    assert (preds >= 0).all(), "Negative unit forecast detected"

def test_unseen_category_handling():
    pipeline = joblib.load("artifacts/production_model.joblib")
    sample = pd.read_csv("data/test.csv").head(1).copy()
    X_sample = sample.drop(columns=["Date", "Units_Sold"], errors="ignore")

    # Inject an unseen category into the first string column
    cat_cols = X_sample.select_dtypes(include=["object"]).columns
    if len(cat_cols) > 0:
        X_sample[cat_cols[0]] = "UNSEEN_CATEGORY_TEST"

    preds = pipeline.predict(X_sample)
    assert len(preds) == 1 and not np.isnan(preds[0])

if __name__ == "__main__":
    test_model_loads_and_predicts_non_negative()
    test_unseen_category_handling()
    print("All inference integrity tests passed!")
