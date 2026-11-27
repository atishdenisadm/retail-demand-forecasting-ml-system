import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

print("Loading validation data and production model...")
val = pd.read_csv("data/val.csv")
X_val = val.drop(columns=["Date", "Units_Sold"])
y_val = val["Units_Sold"]

pipeline = joblib.load("artifacts/production_model.joblib")

# Extract the trained XGBoost model and the preprocessor
model = pipeline.named_steps['model']
preprocessor = pipeline.named_steps['preprocessor']

# Extract feature names after One-Hot Encoding
print("Extracting feature importances...")
num_cols = preprocessor.transformers_[0][2]
cat_encoder = preprocessor.transformers_[1][1]
cat_cols_raw = preprocessor.transformers_[1][2]
cat_cols = cat_encoder.get_feature_names_out(cat_cols_raw)

# Combine all feature names
feature_names = num_cols + list(cat_cols)
importances = model.feature_importances_

# Create a DataFrame for top 10 features
feat_imp_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values(by='Importance', ascending=False).head(10)

# 1. Plot Feature Importance
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feat_imp_df, palette='viridis')
plt.title('Top 10 Drivers of Retail Demand (XGBoost Feature Importance)')
plt.xlabel('Relative Importance')
plt.ylabel('Feature')
plt.tight_layout()
plt.savefig('artifacts/feature_importance.png')
print("✅ Saved Feature Importance plot to artifacts/feature_importance.png")

# 2. Plot Actual vs Predicted (First 100 predictions for visual clarity)
y_pred = pipeline.predict(X_val)
y_pred = np.clip(y_pred, a_min=0, a_max=None)

plt.figure(figsize=(12, 5))
plt.plot(y_val.values[:100], label='Actual Sales', marker='o', alpha=0.7)
plt.plot(y_pred[:100], label='Predicted Sales', marker='x', alpha=0.7)
plt.title('Actual vs Predicted Units Sold (Validation Sample)')
plt.ylabel('Units Sold')
plt.xlabel('Validation Samples (Time Ordered)')
plt.legend()
plt.tight_layout()
plt.savefig('artifacts/actual_vs_predicted.png')
print("✅ Saved Actual vs Predicted plot to artifacts/actual_vs_predicted.png")
