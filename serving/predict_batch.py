import pandas as pd
import joblib
import argparse
import time

def run_batch_inference(input_path, output_path, model_path):
    print("--- STARTING BATCH INFERENCE ---")
    start_time = time.time()
    
    pipeline = joblib.load(model_path)
    df = pd.read_csv(input_path)
    
    output_df = df[['Store_ID', 'Product_ID', 'Date']].copy()
    
    drop_cols = ['Date']
    if 'Units_Sold' in df.columns:
        drop_cols.append('Units_Sold')
        
    X_batch = df.drop(columns=drop_cols, errors='ignore')
    
    predictions = pipeline.predict(X_batch)
    
    output_df['Predicted_Units_Sold'] = predictions
    output_df['Predicted_Units_Sold'] = output_df['Predicted_Units_Sold'].clip(lower=0)
    
    output_df.to_csv(output_path, index=False)
    
    end_time = time.time()
    throughput = len(X_batch) / (end_time - start_time)
    
    print("--- BATCH INFERENCE COMPLETE ---")
    print(f"Predictions successfully saved to {output_path}")
    print(f"Empirical Throughput: {throughput:.2f} records/second")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="data/test.csv")
    parser.add_argument("--output", type=str, default="data/predictions.csv")
    parser.add_argument("--model", type=str, default="artifacts/production_model.joblib")
    
    args = parser.parse_args()
    run_batch_inference(args.input, args.output, args.model)
