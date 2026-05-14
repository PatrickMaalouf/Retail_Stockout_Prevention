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

def analyze_days():
    print("--- Analyzing Stockout Days ---")
    
    # 1. Load Data
    print("Loading data...")
    X_seq = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_seq.npy'))
    X_static = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_static.npy'))
    y_real = np.load(os.path.join(PROCESSED_DATA_DIR, 'y.npy'))
    
    # Load raw data to get actual dates
    print("Loading dates...")
    df_raw = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, 'fused_training_data.csv'))
    df_store1 = df_raw[df_raw['store_nbr'] == 1].sort_values(['item_nbr', 'date'])
    
    # We need to reconstruct the dates corresponding to the Test Set
    # This is tricky because X_seq is a sliding window. 
    # The simplest way: The Test Set is the last 20% of the sorted dataframe rows *that were valid sequences*.
    # For this analysis, we will approximate using the 'day_of_week' feature inside X_seq.
    
    # 2. Split Test Data
    split_index = int(len(y_real) * 0.80)
    X_seq_test = X_seq[split_index:]
    X_static_test = X_static[split_index:]
    y_real_test = y_real[split_index:]
    
    # 3. Predict
    print("Running AI Predictions...")
    model = load_model(os.path.join(MODELS_DIR, 'final_model_mae.keras'), safe_mode=False)
    y_pred = model.predict([X_seq_test, X_static_test], verbose=0).flatten()
    
    # 4. Extract "Day of Week" from the Input Data
    # In '03_multi_input_prep.py', we scaled 'day_of_week' (0-6) to (0-1).
    # It was the 4th column in X_seq (index 3).
    # X_seq shape is (Samples, 30, 5). We want the day of the TARGET (the day after the sequence).
    # But wait, our X_seq contains the *past* 30 days.
    # The target day's "Day of Week" isn't explicitly in X_seq.
    # However, the LAST day in the sequence (index 29) is "Yesterday".
    # So Target Day = (Yesterday's Day + 1) % 7.
    
    # Let's grab the normalized day from the last step of the sequence
    # Feature index 3 is 'day_of_week'
    yesterday_day_norm = X_seq_test[:, -1, 3] 
    
    # Un-scale: We know MinMax scaled 0-6 to 0-1. So multiply by 6 and round.
    yesterday_day = np.round(yesterday_day_norm * 6).astype(int)
    
    # Calculate Target Day (Today)
    target_day = (yesterday_day + 1) % 7
    
    # Map to names
    days_map = {0: 'Mon', 1: 'Tue', 2: 'Wed', 3: 'Thu', 4: 'Fri', 5: 'Sat', 6: 'Sun'}
    
    # 5. Identify Stockouts
    stockouts = []
    
    for i in range(len(y_real_test)):
        real = y_real_test[i]
        pred = y_pred[i]
        
        # If Real > Predicted significantly
        if real > (pred + 0.005): # Threshold to filter noise
            stockouts.append(target_day[i])
            
    # 6. Plotting
    print(f"Found {len(stockouts)} stockout events.")
    
    # Convert to DataFrame for easier plotting
    df_stockouts = pd.DataFrame(stockouts, columns=['day_index'])
    df_stockouts['day_name'] = df_stockouts['day_index'].map(days_map)
    
    # Order for the plot
    order = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    
    plt.figure(figsize=(10, 6))
    sns.countplot(x='day_name', data=df_stockouts, order=order, palette='viridis')
    plt.title("Frequency of Stockouts by Day of Week")
    plt.ylabel("Number of Stockout Events")
    plt.xlabel("Day")
    plt.grid(axis='y', alpha=0.3)
    
    save_path = os.path.join(IMG_DIR, 'stockout_day_analysis.png')
    plt.savefig(save_path)
    print(f"Analysis saved to {save_path}")
    print("Open the image to see which day is your 'Problem Day'!")

if __name__ == "__main__":
    analyze_days()