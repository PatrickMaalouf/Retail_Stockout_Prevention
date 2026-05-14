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
if not os.path.exists(IMG_DIR): os.makedirs(IMG_DIR)

def visualize_stockouts():
    print("--- Starting Phase 5: Visualization ---")
    
    # 1. Load Data
    print("Loading test data...")
    X_seq = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_seq.npy'))
    X_static = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_static.npy'))
    y = np.load(os.path.join(PROCESSED_DATA_DIR, 'y.npy'))
    
    # 2. Split (Same logic as training)
    split_index = int(len(y) * 0.80)
    
    # We only need the TEST data for visualization
    X_seq_test = X_seq[split_index:]
    X_static_test = X_static[split_index:]
    y_test = y[split_index:]
    
    # 3. Load Model & Predict
    print("Loading Model...")
    # FIX: Add safe_mode=False to allow loading the Lambda slicing layers
    model = load_model(os.path.join(MODELS_DIR, 'final_model_mae.keras'), safe_mode=False)
    
    print("Generating Predictions...")
    predictions = model.predict([X_seq_test, X_static_test])
    
    # 4. Prepare for Plotting (Subset)
    # Plotting 200,000 points is messy. Let's look at the first 100 days of ONE item.
    
    # Find indices for the first item in the test set
    first_item_id = X_static_test[0, 0] # Get ID of first item
    
    # Filter to get only rows for this item
    mask = X_static_test[:, 0] == first_item_id
    
    # Apply filter and take first 60 days (2 months)
    y_real_subset = y_test[mask][:60]
    y_pred_subset = predictions[mask][:60].flatten()
    
    # 5. INVERSE TRANSFORM (Approximate)
    # Let's assume Max Sales for this item was approx 15 units.
    scale_factor = 15 
    
    real_units = y_real_subset * scale_factor
    pred_units = y_pred_subset * scale_factor
    
    # 6. Plot
    print("Generating Graph...")
    plt.figure(figsize=(12, 6))
    
    # Plot Lines
    plt.plot(real_units, label='Real Demand (Sales)', color='blue', marker='o', alpha=0.5)
    plt.plot(pred_units, label='AI Prediction (Stock)', color='orange', linewidth=2)
    
    # Highlight Stockouts
    # Find days where Real > Predicted
    stockout_indices = np.where(real_units > pred_units)[0]
    stockout_values = real_units[stockout_indices]
    
    plt.scatter(stockout_indices, stockout_values, color='red', s=100, zorder=5, label='Stockout Risk')
    
    plt.title(f"Stockout Prediction Analysis: Item #{int(first_item_id)}")
    plt.xlabel("Day")
    plt.ylabel("Units Sold (Estimated)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save
    save_path = os.path.join(IMG_DIR, 'stockout_visualization.png')
    plt.savefig(save_path)
    print(f"Graph saved to: {save_path}")
    print("Open the 'images' folder to see your final thesis result!")

if __name__ == "__main__":
    visualize_stockouts()