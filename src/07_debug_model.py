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

def debug_best_seller():
    print("--- Debugging Model on BEST SELLER ---")
    
    # 1. Load Raw Data to find the Best Seller
    print("Loading raw data to find top item...")
    df_raw = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, 'fused_training_data.csv'))
    
    # Filter for Store 1
    df_store1 = df_raw[df_raw['store_nbr'] == 1]
    
    # Group by Item and sum sales to find the king
    best_seller = df_store1.groupby('item_nbr')['unit_sales'].sum().sort_values(ascending=False).index[0]
    print(f"The Best Selling Item is ID: {best_seller}")
    
    # Get the REAL MAX sales for this item (for correct un-scaling)
    item_data = df_store1[df_store1['item_nbr'] == best_seller]
    real_max = item_data['unit_sales'].max()
    print(f"Real Max Sales for this item: {real_max} units")

    # 2. Load Processed Data
    print("Loading Numpy arrays...")
    X_seq = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_seq.npy'))
    X_static = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_static.npy'))
    y = np.load(os.path.join(PROCESSED_DATA_DIR, 'y.npy'))
    
    # Recover the Encoded ID for this best seller
    # We find the first occurrence in the raw data to match the static ID
    # (This assumes the arrays were built sorted, which they were)
    # A safer way is to match via the mapping logic again:
    sorted_items = sorted(df_store1['item_nbr'].unique())
    encoded_id = sorted_items.index(best_seller)
    print(f"Encoded ID for model: {encoded_id}")
    
    # 3. Filter Test Data for ONLY this item
    # We look at the Static Array (Column 0 is Item ID)
    # We use the LAST 20% (Test Set)
    split_index = int(len(y) * 0.80)
    
    X_static_test = X_static[split_index:]
    X_seq_test = X_seq[split_index:]
    y_test = y[split_index:]
    
    # Create a mask for our specific item
    mask = X_static_test[:, 0] == encoded_id
    
    X_seq_item = X_seq_test[mask]
    X_static_item = X_static_test[mask]
    y_real_item = y_test[mask]
    
    if len(y_real_item) == 0:
        print("Error: No test data found for this item. It might have stopped selling in 2017.")
        return

    # 4. Predict
    print("Predicting...")
    model = load_model(os.path.join(MODELS_DIR, 'final_model_mae.keras'), safe_mode=False)
    preds = model.predict([X_seq_item, X_static_item], verbose=0).flatten()
    
    # 5. Un-Scale Properly
    # We multiply by real_max because our MinMax scaler was 0-1
    # (Note: This is an approximation. Ideally we use the fitted scaler, but this is much closer than '15')
    y_real_scaled = y_real_item * real_max
    y_pred_scaled = preds * real_max
    
    # 6. Plot
    plt.figure(figsize=(14, 7))
    # Plot last 60 days
    limit = 60
    plt.plot(y_real_scaled[:limit], label='Real Sales', color='blue', marker='o')
    plt.plot(y_pred_scaled[:limit], label='AI Prediction', color='orange', linewidth=2, linestyle='--')
    
    plt.title(f"Debug Analysis: Best Seller #{best_seller} (Max Daily Sales: {real_max})")
    plt.ylabel("Units Sold")
    plt.xlabel("Days into Test Period")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    save_path = os.path.join(IMG_DIR, 'debug_best_seller.png')
    plt.savefig(save_path)
    print(f"Saved debug graph to {save_path}")

if __name__ == "__main__":
    debug_best_seller()