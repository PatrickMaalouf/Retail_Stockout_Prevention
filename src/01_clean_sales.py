import pandas as pd
import numpy as np
import os
import gc

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')

def clean_and_combine_years():
    print("--- Cleaning Sales Data (2016 & 2017) ---")
    
    # 1. Load the years we care about
    # We define types to keep memory usage low
    dtypes = {
        'id': 'int32',
        'item_nbr': 'int32',
        'store_nbr': 'int8',
        'unit_sales': 'float32',
        'onpromotion': 'object'
    }

    print("Loading 2016 data...")
    df_2016 = pd.read_csv(
        os.path.join(PROCESSED_DATA_DIR, 'train_2016.csv'), 
        dtype=dtypes, 
        parse_dates=['date']
    )

    print("Loading 2017 data...")
    df_2017 = pd.read_csv(
        os.path.join(PROCESSED_DATA_DIR, 'train_2017.csv'), 
        dtype=dtypes, 
        parse_dates=['date']
    )

    # 2. Combine them
    print("combining datasets...")
    df_combined = pd.concat([df_2016, df_2017], axis=0)
    
    # Free up memory by deleting the individual frames
    del df_2016, df_2017
    gc.collect()

    # 3. Clean: Clip Negatives
    # If unit_sales is -5, make it 0
    print("Clipping negative sales...")
    negative_count = (df_combined['unit_sales'] < 0).sum()
    print(f"Found {negative_count} rows with negative sales. Setting them to 0.")
    
    # The actual clipping logic
    df_combined['unit_sales'] = df_combined['unit_sales'].clip(lower=0)

    # 4. Clean: Promotion Column
    # Fill NaN with False, then convert to boolean (True/False)
    print("Fixing promotion column...")
    df_combined['onpromotion'] = df_combined['onpromotion'].fillna(False).astype(bool)

    # 5. Save
    output_path = os.path.join(PROCESSED_DATA_DIR, 'sales_2016_2017_cleaned.csv')
    print(f"Saving to {output_path}...")
    df_combined.to_csv(output_path, index=False)
    
    print("SUCCESS: Sales data is clean and ready for Fusion.")

if __name__ == "__main__":
    clean_and_combine_years()