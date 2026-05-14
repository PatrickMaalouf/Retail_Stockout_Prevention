import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import tensorflow as tf
from tensorflow.keras.models import load_model
import re # Regex for cleaning filenames

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
IMG_DIR = os.path.join(BASE_DIR, 'images')

def batch_visualize_named(limit=15):
    print(f"--- Starting Named Batch Visualization (Top {limit} Items) ---")
    
    # 1. Load Data
    print("Loading Numpy arrays...")
    X_seq = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_seq.npy'))
    X_static = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_static.npy'))
    y = np.load(os.path.join(PROCESSED_DATA_DIR, 'y.npy'))
    
    print("Loading raw context data (to fetch Item Names)...")
    df_raw = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, 'fused_training_data.csv'))
    df_store1 = df_raw[df_raw['store_nbr'] == 1]
    
    # 2. Identify Test Set Split
    split_index = int(len(y) * 0.80)
    X_static_test = X_static[split_index:]
    
    # 3. Find Top Active Items
    print("Identifying top active items...")
    unique_test_items = np.unique(X_static_test[:, 0]) # Encoded IDs
    sorted_items = sorted(df_store1['item_nbr'].unique())
    
    candidates = []
    
    for enc_id in unique_test_items:
        real_id = sorted_items[int(enc_id)]
        
        # Get Item Metadata (Family) for the name
        # We grab the first row matching this item to get its static family
        item_row = df_store1[df_store1['item_nbr'] == real_id].iloc[0]
        family_name = str(item_row['family'])
        
        # Calculate volume
        volume = df_store1[df_store1['item_nbr'] == real_id]['unit_sales'].sum()
        
        candidates.append({
            'real_id': real_id,
            'enc_id': int(enc_id),
            'family': family_name,
            'volume': volume
        })
    
    # Sort by volume and take top N
    df_candidates = pd.DataFrame(candidates).sort_values('volume', ascending=False).head(limit)
    print(f"Selected Top {limit} items. Generating reports...")
    
    # 4. Load Model
    model = load_model(os.path.join(MODELS_DIR, 'final_model_mae.keras'), safe_mode=False)
    
    # 5. Loop and Plot
    for i, row in df_candidates.iterrows():
        real_id = row['real_id']
        enc_id = row['enc_id']
        family = row['family']
        
        # Sanitize Filename (Replace spaces/slashes with underscores)
        # e.g. "GROCERY I" -> "GROCERY_I"
        family_clean = re.sub(r'[^a-zA-Z0-9]', '_', family)
        
        print(f"Processing: {family} (#{real_id})...")
        
        # Extract specific item data
        mask = X_static[split_index:, 0] == enc_id
        
        X_seq_item = X_seq[split_index:][mask]
        X_static_item = X_static[split_index:][mask]
        y_real_item = y[split_index:][mask]
        
        # Predict
        preds = model.predict([X_seq_item, X_static_item], verbose=0).flatten()
        
        # Un-Scale
        item_max_sales = df_store1[df_store1['item_nbr'] == real_id]['unit_sales'].max()
        y_real_scaled = y_real_item * item_max_sales
        y_pred_scaled = preds * item_max_sales
        
        # Plotting
        plt.figure(figsize=(12, 6))
        plot_len = min(90, len(y_real_scaled))
        
        plt.plot(y_real_scaled[:plot_len], label='Real Demand', color='blue', marker='o', alpha=0.5, markersize=4)
        plt.plot(y_pred_scaled[:plot_len], label='AI Forecast', color='orange', linewidth=2)
        
        # Stockout Dots
        stockout_indices = np.where(y_real_scaled[:plot_len] > y_pred_scaled[:plot_len])[0]
        if len(stockout_indices) > 0:
             plt.scatter(stockout_indices, y_real_scaled[stockout_indices], color='red', s=30, zorder=5, label='Stockout Risk')

        plt.title(f"Stockout Analysis: {family} (Item #{real_id})")
        plt.ylabel("Units")
        plt.xlabel("Days (Test Period)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Save with NEW NAME format
        filename = f"report_{family_clean}_{real_id}.png"
        save_path = os.path.join(IMG_DIR, filename)
        plt.savefig(save_path)
        plt.close()
        
    print(f"\nSUCCESS: Generated {limit} named graphs in '{IMG_DIR}'.")

if __name__ == "__main__":
    batch_visualize_named()