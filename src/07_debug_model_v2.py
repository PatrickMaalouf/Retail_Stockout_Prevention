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

def debug_active_best_seller():
    print("--- Debugging Model on BEST ACTIVE SELLER ---")
    
    # 1. Load Processed Data FIRST
    print("Loading Numpy arrays...")
    X_seq = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_seq.npy'))
    X_static = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_static.npy'))
    y = np.load(os.path.join(PROCESSED_DATA_DIR, 'y.npy'))
    
    # Define Split
    split_index = int(len(y) * 0.80)
    
    # 2. Identify Items in the TEST SET
    # We only care about items that exist in the last 20% of data
    X_static_test = X_static[split_index:]
    unique_test_items = np.unique(X_static_test[:, 0]) # These are Encoded IDs
    
    print(f"Found {len(unique_test_items)} unique items in the Test Set.")

    # 3. Load Raw Data to find the 'King' among these survivors
    print("Loading raw data to rank them...")
    df_raw = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, 'fused_training_data.csv'))
    df_store1 = df_raw[df_raw['store_nbr'] == 1]
    
    # Re-create the mapping (Real ID -> Encoded ID)
    sorted_items = sorted(df_store1['item_nbr'].unique())
    
    # Find the Real IDs of the survivors
    # We map Encoded -> Real
    survivor_real_ids = [sorted_items[int(enc_id)] for enc_id in unique_test_items]
    
    # Filter raw dataframe to only include survivors
    df_survivors = df_store1[df_store1['item_nbr'].isin(survivor_real_ids)]
    
    # Now find the Best Seller among the survivors
    best_seller = df_survivors.groupby('item_nbr')['unit_sales'].sum().sort_values(ascending=False).index[0]
    
    print(f"The Best Selling ACTIVE Item is ID: {best_seller}")
    
    # Get Max Sales (for scaling)
    real_max = df_store1[df_store1['item_nbr'] == best_seller]['unit_sales'].max()
    print(f"Real Max Sales for this item: {real_max}")
    
    # Get Encoded ID
    encoded_id = sorted_items.index(best_seller)

    # 4. Prepare Test Data for this specific item
    mask = X_static_test[:, 0] == encoded_id
    
    X_seq_item = X_seq[split_index:][mask]
    X_static_item = X_static[split_index:][mask]
    y_real_item = y[split_index:][mask]
    
    # 5. Predict
    print("Predicting...")
    model = load_model(os.path.join(MODELS_DIR, 'final_model_mae.keras'), safe_mode=False)
    preds = model.predict([X_seq_item, X_static_item], verbose=0).flatten()
    
    # 6. Un-Scale
    y_real_scaled = y_real_item * real_max
    y_pred_scaled = preds * real_max
    
    # 7. Plot
    plt.figure(figsize=(14, 7))
    limit = 100 # Look at 100 days
    plt.plot(y_real_scaled[:limit], label='Real Sales', color='blue', marker='o', alpha=0.6)
    plt.plot(y_pred_scaled[:limit], label='AI Prediction', color='orange', linewidth=2)
    
    plt.title(f"Best Seller Analysis: Item #{best_seller} (Max: {real_max})")
    plt.ylabel("Units Sold")
    plt.xlabel("Days into Test Period")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    save_path = os.path.join(IMG_DIR, 'debug_active_best_seller.png')
    plt.savefig(save_path)
    print(f"Graph saved to {save_path}")
    print("Check the image now!")

if __name__ == "__main__":
    debug_active_best_seller()