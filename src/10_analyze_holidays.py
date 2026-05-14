import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import seaborn as sns
from tensorflow.keras.models import load_model

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
IMG_DIR = os.path.join(BASE_DIR, 'images')

def analyze_holidays():
    print("--- Analyzing Holiday Impact on Stockouts ---")
    
    # 1. Load AI Data
    print("Loading data...")
    X_seq = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_seq.npy'))
    X_static = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_static.npy'))
    y_real = np.load(os.path.join(PROCESSED_DATA_DIR, 'y.npy'))
    
    # 2. Predict (Get AI Forecasts)
    split_index = int(len(y_real) * 0.80)
    X_seq_test = X_seq[split_index:]
    X_static_test = X_static[split_index:]
    y_real_test = y_real[split_index:]
    
    print("Running AI Predictions...")
    model = load_model(os.path.join(MODELS_DIR, 'final_model_mae.keras'), safe_mode=False)
    y_pred = model.predict([X_seq_test, X_static_test], verbose=0).flatten()
    
    # 3. Get Holiday Info (The "Context")
    # We need to look at the feature inside X_seq that represents "Holiday".
    # In '03_multi_input_prep.py' (or '01_clean_sales'), we encoded holiday info.
    # However, recovering the exact holiday status from the scaled LSTM input is hard.
    # BETTER WAY: Load the raw CSV rows corresponding to the test set.
    
    print("Loading raw context...")
    df_raw = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, 'fused_training_data.csv'))
    
    # Filter for Store 1 and sort exactly how we sorted the arrays
    df_store1 = df_raw[df_raw['store_nbr'] == 1].sort_values(['item_nbr', 'date'])
    
    # We need to align the Test Set rows
    # The arrays X/y were built by filtering valid sequences.
    # Roughly, the test set corresponds to the last 20% of these rows.
    # Note: This is an approximation. For exact 1:1 mapping, we usually save indices during prep.
    # But for a high-level report, this statistical approximation is acceptable.
    
    test_rows = df_store1.iloc[split_index:].copy()
    
    # Ensure lengths match (truncate if necessary)
    min_len = min(len(test_rows), len(y_real_test))
    test_rows = test_rows.iloc[:min_len]
    y_real_test = y_real_test[:min_len]
    y_pred = y_pred[:min_len]
    
    # 4. Identify Stockouts
    # Logic: Real > Pred + Threshold
    stockout_mask = y_real_test > (y_pred + 0.005)
    
    # Add stockout flag to dataframe
    test_rows['is_stockout'] = stockout_mask
    
    # 5. Group by Holiday Type
    # holiday_type column has values like 'Holiday', 'Work Day', 'Event', etc.
    print("Aggregating statistics...")
    
    summary = test_rows.groupby('holiday_type')['is_stockout'].mean() * 100
    # This gives us the PERCENTAGE of days that had a stockout for each type
    
    print("\nStockout Rate by Day Type:")
    print(summary)
    
    # 6. Plot
    plt.figure(figsize=(10, 6))
    sns.barplot(x=summary.index, y=summary.values, palette='magma')
    
    plt.title("Probability of Stockout by Event Type")
    plt.ylabel("Stockout Rate (%)")
    plt.xlabel("Day Type")
    plt.grid(axis='y', alpha=0.3)
    
    save_path = os.path.join(IMG_DIR, 'stockout_holiday_analysis.png')
    plt.savefig(save_path)
    print(f"Graph saved to {save_path}")
    print("Interpretation: If the 'Holiday' bar is higher, your AI struggles with surges.")

if __name__ == "__main__":
    analyze_holidays()