import pandas as pd

def load_and_clean_global(filepath):
    """Loads data, fixes types, removes duplicates, and drops useless IDs."""
    print("--- 1. GLOBAL DATA LOADING & CLEANING ---")
    df = pd.read_csv(filepath)

    # 1. Fix Data Types
    df['Date'] = pd.to_datetime(df['Date'])

    # 2. Drop identifiers that have no predictive power
    if 'Transaction_ID' in df.columns:
        df = df.drop(columns=['Transaction_ID'])
        print("Dropped 'Transaction_ID' (not useful for forecasting)")

    # 3. Remove exact duplicate rows
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        df = df.drop_duplicates()
        print(f"Removed {duplicates} duplicate rows.")
    else:
        print("No duplicate rows found.")

    # 4. Check for missing values (We will FIX these AFTER the split)
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        print(f"WARNING - Missing values found (Will be imputed in train.py):\n{missing}")
    else:
        print("No missing values found.")

    # Sort chronologically to prevent leakage
    df = df.sort_values(by='Date').reset_index(drop=True)
    return df

def temporal_split(df):
    """Splits data strictly by time cutoffs to prevent look-ahead leakage."""
    print("\n--- 2. TEMPORAL SPLITTING (LEAKAGE PREVENTION) ---")

    train = df[df['Date'] < '2026-01-01'].copy()
    val = df[(df['Date'] >= '2026-01-01') & (df['Date'] < '2026-07-01')].copy()
    test = df[df['Date'] >= '2026-07-01'].copy()

    print(f"Train set: {len(train)} rows")
    print(f"Validation set: {len(val)} rows")
    print(f"Test set: {len(test)} rows")

    return train, val, test

if __name__ == "__main__":
    df = load_and_clean_global("data/retail_sales_forecast_dataset.csv")
    train, val, test = temporal_split(df)

    train.to_csv("data/train.csv", index=False)
    val.to_csv("data/val.csv", index=False)
    test.to_csv("data/test.csv", index=False)
    print("\nSplits saved to data/ folder successfully!")
