import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import tensorflow as tf
from tensorflow.keras.models import load_model

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
IMG_DIR = os.path.join(BASE_DIR, 'images')

def forecast_future_robust(days_to_predict=14):
    print(f"--- Generating Robust {days_to_predict}-Day Future Forecast ---")
    
    # 1. Load Data
    X_seq = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_seq.npy'))
    X_static = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_static.npy'))
    
    # Load Raw Data for Scaling
    df_raw = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, 'fused_training_data.csv'))
    df_store1 = df_raw[df_raw['store_nbr'] == 1]
    
    # Pick the Best Seller (Item #1503844 from your screenshot)
    # We use the specific item from your graph to fix it
    target_item_id = 1503844 
    print(f"Forecasting for Item: {target_item_id}")
    
    # Find Encoded ID
    sorted_items = sorted(df_store1['item_nbr'].unique())
    try:
        encoded_id = sorted_items.index(target_item_id)
    except ValueError:
        print(f"Item {target_item_id} not found in Store 1. Picking top seller instead.")
        target_item_id = df_store1.groupby('item_nbr')['unit_sales'].sum().sort_values(ascending=False).index[0]
        encoded_id = sorted_items.index(target_item_id)

    # Get the last known sequence
    item_indices = np.where(X_static[:, 0] == encoded_id)[0]
    last_idx = item_indices[-1]
    
    current_seq = X_seq[last_idx].copy()
    current_static = X_static[last_idx].reshape(1, 2)
    
    # Load Model
    model = load_model(os.path.join(MODELS_DIR, 'final_model_mae.keras'), safe_mode=False)
    
    future_predictions = []
    
    print("Running recursive simulation with Safety Clips...")
    
    for day in range(days_to_predict):
        # A. Predict
        input_seq = current_seq.reshape(1, 30, 5)
        pred_normalized = model.predict([input_seq, current_static], verbose=0)[0][0]
        
        # --- FIX 1: SAFETY CLIP ---
        # If prediction is negative, force it to 0.
        # If prediction is weirdly huge (> 1.0 scaled), clip it to 1.0
        safe_pred = max(0.0, min(1.0, pred_normalized))
        
        future_predictions.append(safe_pred)
        
        # B. Update Sequence
        # 1. Sales (Use the SAFE prediction)
        new_sales = safe_pred
        
        # 2. Promo (Assume 0)
        new_promo = 0.0
        
        # 3. Oil (Keep constant)
        new_oil = current_seq[-1, 2]
        
        # 4. Day of Week (Cycle 0.0 to 1.0)
        # We approximate the step size based on previous days
        last_day = current_seq[-1, 3]
        second_last_day = current_seq[-2, 3]
        # Calculate step (usually ~0.14 for 1/7th)
        step = max(0.1, abs(last_day - second_last_day))
        
        new_day = last_day + step
        if new_day > 1.05: new_day = 0.0 # Reset to Monday
        
        # 5. Holiday (Assume 0)
        new_holiday = 0.0
        
        new_row = np.array([new_sales, new_promo, new_oil, new_day, new_holiday])
        current_seq = np.vstack([current_seq[1:], new_row])
        
    # Un-Scale
    real_max = df_store1[df_store1['item_nbr'] == target_item_id]['unit_sales'].max()
    forecast_values = np.array(future_predictions) * real_max
    
    # Plot
    plt.figure(figsize=(10, 6))
    days = range(1, days_to_predict + 1)
    
    plt.plot(days, forecast_values, color='#ff7f0e', marker='o', linewidth=3, label='AI Forecast (Corrected)')
    
    # Add value labels
    for x, y in zip(days, forecast_values):
        plt.text(x, y + (real_max*0.02), f"{int(y)}", ha='center', fontsize=9)
    
    plt.title(f"Future Demand Forecast: Item #{target_item_id}")
    plt.xlabel("Days into Future")
    plt.ylabel("Projected Sales")
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    save_path = os.path.join(IMG_DIR, 'future_forecast_fixed.png')
    plt.savefig(save_path)
    print(f"Fixed Graph saved to: {save_path}")

if __name__ == "__main__":
    forecast_future_robust()