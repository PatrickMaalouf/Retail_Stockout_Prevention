import numpy as np
import pandas as pd
import os
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

def generate_report():
    print("--- Generating Final Stockout Report ---")

    # 1. Load the Test Data
    print("Loading test data...")
    X_seq = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_seq.npy'))
    X_static = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_static.npy'))
    y_real = np.load(os.path.join(PROCESSED_DATA_DIR, 'y.npy'))

    # Time-Based Split (Same as before)
    split_index = int(len(y_real) * 0.80)
    X_seq_test = X_seq[split_index:]
    X_static_test = X_static[split_index:]
    y_real_test = y_real[split_index:]

    # 2. Recover Real Item IDs
    print("Recovering Item IDs...")
    df_raw = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, 'fused_training_data.csv'))
    df_store1 = df_raw[df_raw['store_nbr'] == 1]
    
    # Sort unique real IDs to match the encoder's logic (0, 1, 2...)
    real_item_ids = sorted(df_store1['item_nbr'].unique())

    # 3. Predict
    print("Running AI Predictions (This may take a moment)...")
    
    # FIX: safe_mode=False allows loading the Lambda slicing layers
    model = load_model(os.path.join(MODELS_DIR, 'final_model_mae.keras'), safe_mode=False)
    
    y_pred = model.predict([X_seq_test, X_static_test], verbose=0).flatten()

    # 4. Analyze Stockouts
    print("Analyzing Stockout Incidents...")
    
    stockout_data = []
    
    # Loop through test results
    for i in range(len(y_real_test)):
        real = y_real_test[i]
        pred = y_pred[i]
        
        # LOGIC: If Real Demand > Predicted Stock, we have a problem.
        # We add a small threshold (0.001) to ignore tiny rounding errors.
        if real > (pred + 0.001):
            
            # Get the Encoded ID from the static input (Column 0)
            encoded_id = int(X_static_test[i, 0])
            
            # Map to Real ID
            real_id = real_item_ids[encoded_id]
            
            # Calculate "Lost Sales" (Severity)
            deficit = real - pred
            
            stockout_data.append({
                'Item_ID': real_id,
                'Real_Demand': real,
                'Predicted_Stock': pred,
                'Deficit_Severity': deficit
            })

    # 5. Create Summary DataFrame
    df_report = pd.DataFrame(stockout_data)
    
    if df_report.empty:
        print("Good news! No stockouts detected in the test set.")
        return

    # Count how many times each item ran out of stock
    summary = df_report.groupby('Item_ID').agg(
        Stockout_Count=('Item_ID', 'count'),
        Total_Deficit_Severity=('Deficit_Severity', 'sum')
    ).sort_values('Stockout_Count', ascending=False)

    # 6. Print The "Hit List"
    print("\n" + "="*50)
    print("CRITICAL STOCKOUT REPORT (TOP 10 ITEMS)")
    print("="*50)
    print(f"{'Item ID':<15} | {'Stockout Days':<15} | {'Severity Score'}")
    print("-" * 50)
    
    for item_id, row in summary.head(10).iterrows():
        print(f"{item_id:<15} | {row['Stockout_Count']:<15} | {row['Total_Deficit_Severity']:.4f}")
    
    print("-" * 50)
    
    # Save full report
    report_path = os.path.join(BASE_DIR, 'final_stockout_report.csv')
    summary.to_csv(report_path)
    print(f"\nFull report saved to: {report_path}")
    print("Interpretation: 'Stockout Days' is how often the AI under-predicted.")

if __name__ == "__main__":
    generate_report()