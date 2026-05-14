import pandas as pd
import numpy as np
import os
import gc # Garbage Collector to save RAM

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_DIR = os.path.join(BASE_DIR, 'data', 'raw')
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')

def fuse_data():
    print("--- Starting Phase 2: Data Fusion ---")

    # STEP 1: LOAD METADATA (The small context files)
    print("Loading metadata files...")
    
    # A. Stores (Raw) - Contains City, State, Type, Cluster
    df_stores = pd.read_csv(os.path.join(RAW_DATA_DIR, 'stores.csv'))
    
    # B. Items (Raw) - Contains Family, Class, Perishable
    df_items = pd.read_csv(os.path.join(RAW_DATA_DIR, 'items.csv'))
    
    # C. Oil (Cleaned) - Contains Daily Oil Price
    df_oil = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, 'oil_cleaned.csv'))
    df_oil['date'] = pd.to_datetime(df_oil['date'])
    
    # D. Holidays (Mapped) - Contains Holiday Type per Store
    df_holidays = pd.read_csv(os.path.join(PROCESSED_DATA_DIR, 'holidays_by_store.csv'))
    df_holidays['date'] = pd.to_datetime(df_holidays['date'])
    # Rename 'type' to 'holiday_type' so it doesn't conflict with Store 'type'
    df_holidays = df_holidays.rename(columns={'type': 'holiday_type'})

    # STEP 2: LOAD MAIN SALES DATA (The cleaned 2016-2017 file)
    print("Loading Sales Data (2016-2017)...")
    # We use specific types to keep the file size in RAM small
    dtypes = {
        'id': 'int32',
        'item_nbr': 'int32',
        'store_nbr': 'int8',
        'unit_sales': 'float32',
        'onpromotion': 'bool'
    }
    
    df_sales = pd.read_csv(
        os.path.join(PROCESSED_DATA_DIR, 'sales_2016_2017_cleaned.csv'),
        dtype=dtypes,
        parse_dates=['date']
    )

    # STEP 3: THE FUSION (Merging)
    # This is where we combine the tables.
    
    # A. Merge Stores (Match on Store ID)
    print("Merging Stores...")
    df_sales = pd.merge(df_sales, df_stores, on='store_nbr', how='left')
    
    # B. Merge Items (Match on Item ID)
    print("Merging Items...")
    df_sales = pd.merge(df_sales, df_items, on='item_nbr', how='left')
    
    # C. Merge Oil (Match on Date)
    print("Merging Oil...")
    df_sales = pd.merge(df_sales, df_oil, on='date', how='left')
    
    # D. Merge Holidays (Match on Date AND Store ID)
    # This is the "Smart Merge" we prepared for in Phase 1
    print("Merging Holidays...")
    df_sales = pd.merge(df_sales, df_holidays, on=['date', 'store_nbr'], how='left')

    # STEP 4: HANDLING MISSING VALUES (Post-Merge Cleanup)
    print("Handling Missing Values in Context Data...")
    
    # If a row didn't match a holiday, it means it's a normal Work Day.
    # The merge created 'NaN' (Not a Number), so we fill it with text.
    df_sales['holiday_type'] = df_sales['holiday_type'].fillna('Work Day')
    df_sales['locale'] = df_sales['locale'].fillna('None')
    df_sales['description'] = df_sales['description'].fillna('Normal Day')
    
    # If oil data is missing (very rare), fill with previous day's price
    df_sales['dcoilwtico'] = df_sales['dcoilwtico'].ffill()

    # STEP 5: FEATURE ENGINEERING (Creating new inputs for AI)
    print("Generating Time Features...")
    # AI models love numbers, not dates. We extract specific cycles.
    df_sales['month'] = df_sales['date'].dt.month.astype('int8')          # 1-12
    df_sales['day_of_week'] = df_sales['date'].dt.dayofweek.astype('int8') # 0=Mon, 6=Sun
    df_sales['day_of_year'] = df_sales['date'].dt.dayofyear.astype('int16') # 1-365

    # STEP 6: SAVE THE MASTER TABLE
    output_path = os.path.join(PROCESSED_DATA_DIR, 'fused_training_data.csv')
    print(f"Saving Master Table to {output_path}...")
    
    # We drop the 'date' column or keep it? 
    # We KEEP it for now because we need to sort by time later for the LSTM model.
    df_sales.to_csv(output_path, index=False)
    
    print("SUCCESS: Data Fusion Complete.")
    print(f"Final Data Shape: {df_sales.shape}")

if __name__ == "__main__":
    fuse_data()