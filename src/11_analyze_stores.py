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

def analyze_departments():
    print("--- Analyzing Store Performance by Department (Family) ---")
    
    # 1. Load Data
    X_seq = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_seq.npy'))
    X_static = np.load(os.path.join(PROCESSED_DATA_DIR, 'X_static.npy'))
    y_real = np.load(os.path.join(PROCESSED_DATA_DIR, 'y.npy'))
    
    # 2. Load Metadata (To get Family Names)
    print("Loading metadata...")
    df_raw = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, 'fused_training_data.csv'))
    df_store1 = df_raw[df_raw['store_nbr'] == 1]
    
    # Create a map: Encoded_ID -> Family Name
    # We sort unique items exactly as the arrays were built
    sorted_items = sorted(df_store1['item_nbr'].unique())
    
    # We need a dictionary: {Encoded_ID: 'GROCERY_I'}
    item_to_family = {}
    for item_id in sorted_items:
        # Get family for this item (just take first occurrence)
        fam = df_store1[df_store1['item_nbr'] == item_id]['family'].iloc[0]
        item_to_family[item_id] = fam

    # 3. Predict
    print("Running Predictions...")
    split_index = int(len(y_real) * 0.80)
    
    X_seq_test = X_seq[split_index:]
    X_static_test = X_static[split_index:]
    y_real_test = y_real[split_index:]
    
    model = load_model(os.path.join(MODELS_DIR, 'final_model_mae.keras'), safe_mode=False)
    y_pred = model.predict([X_seq_test, X_static_test], verbose=0).flatten()
    
    # 4. Analyze Stockouts by Family
    print("Aggregating Department Data...")
    
    results = []
    
    for i in range(len(y_real_test)):
        # Check for Stockout
        if y_real_test[i] > (y_pred[i] + 0.005):
            # Get Encoded ID
            enc_id = int(X_static_test[i, 0])
            # Get Real ID
            real_id = sorted_items[enc_id]
            # Get Family
            family = item_to_family[real_id]
            
            results.append(family)
            
    # 5. Count and Plot
    df_results = pd.DataFrame(results, columns=['Family'])
    
    # Top 10 Worst Departments
    top_bad_depts = df_results['Family'].value_counts().head(10)
    
    print("\nWORST PERFORMING DEPARTMENTS (Most Stockouts):")
    print(top_bad_depts)
    
    plt.figure(figsize=(12, 6))
    sns.barplot(x=top_bad_depts.values, y=top_bad_depts.index, palette='Reds_r')
    
    plt.title("Stockout Intensity by Department (Store 1)")
    plt.xlabel("Number of Stockout Events")
    plt.ylabel("Department")
    plt.grid(axis='x', alpha=0.3)
    
    save_path = os.path.join(IMG_DIR, 'stockout_department_analysis.png')
    plt.savefig(save_path)
    print(f"Graph saved to {save_path}")

if __name__ == "__main__":
    analyze_departments()