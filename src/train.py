import pandas as pd
import numpy as np
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

def calculate_wape(y_true, y_pred):
    """Calculates Weighted Absolute Percentage Error."""
    return np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true))

print("--- 1. LOADING SPLITS ---")
train = pd.read_csv("data/train.csv")
val = pd.read_csv("data/val.csv")

target = "Units_Sold"
drop_cols = ["Date", target]

X_train = train.drop(columns=drop_cols)
y_train = train[target]
X_val = val.drop(columns=drop_cols)
y_val = val[target]

print("\n--- 2. BUILDING PREPROCESSING PIPELINE ---")
numeric_features = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = X_train.select_dtypes(include=['object']).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
    ])

print("\n--- 3. BASELINE COMPARISON (Linear Regression) ---")
baseline_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', LinearRegression())])
baseline_pipeline.fit(X_train, y_train)

# Evaluate Baseline
y_pred_base = baseline_pipeline.predict(X_val)
base_mae = mean_absolute_error(y_val, y_pred_base)
base_wape = calculate_wape(y_val, y_pred_base)

print(f"Baseline MAE:  {base_mae:.2f} units")
print(f"Baseline WAPE: {base_wape:.2%}")

print("\n--- 4. MODEL SELECTION (XGBoost Regressor) ---")
# We use XGBoost to capture complex non-linear retail patterns (like promotions + seasons)
xgb_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                               ('model', XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42))])
xgb_pipeline.fit(X_train, y_train)

# Evaluate XGBoost
y_pred_xgb = xgb_pipeline.predict(X_val)
# XGBoost can sometimes predict slight negatives; we clip to 0 for retail reality
y_pred_xgb = np.clip(y_pred_xgb, a_min=0, a_max=None)

xgb_mae = mean_absolute_error(y_val, y_pred_xgb)
xgb_wape = calculate_wape(y_val, y_pred_xgb)

print(f"XGBoost MAE:  {xgb_mae:.2f} units")
print(f"XGBoost WAPE: {xgb_wape:.2%}")

print("\n--- 5. ARTIFACT SERIALIZATION ---")
if xgb_wape < base_wape:
    print("XGBoost outperformed the Baseline. Saving XGBoost model for production.")
    joblib.dump(xgb_pipeline, "artifacts/production_model.joblib")
else:
    print("Baseline outperformed XGBoost. Saving Baseline model for production.")
    joblib.dump(baseline_pipeline, "artifacts/production_model.joblib")

print("Model saved to artifacts/production_model.joblib")
