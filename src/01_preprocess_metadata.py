import pandas as pd
import numpy as np
import os

# --- CONFIGURATION ---
# We use 'os.path' so this works on both Windows and Mac without errors
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_DIR = os.path.join(BASE_DIR, 'data', 'raw')
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, 'data', 'processed')

def clean_oil_data():
    """
    Reads oil price data and fills missing values using Linear Interpolation.
    """
    print("--- Processing Oil Data ---")
    
    # 1. Load Data
    oil_path = os.path.join(RAW_DATA_DIR, 'oil.csv')
    df_oil = pd.read_csv(oil_path)
    
    # 2. Convert 'date' to a datetime object (crucial for time-series)
    df_oil['date'] = pd.to_datetime(df_oil['date'])
    
    # 3. Set date as index to handle the missing dates
    df_oil = df_oil.set_index('date')
    
    # 4. Resample: This creates empty rows for missing days (Sat/Sun)
    # 'D' means Daily frequency
    df_oil = df_oil.resample('D').mean()
    
    # 5. Interpolate: Fill the NaNs (Not a Number) linearly
    # limit_direction='both' handles missing values at the very start or end
    df_oil['dcoilwtico'] = df_oil['dcoilwtico'].interpolate(method='linear', limit_direction='both')
    
    # 6. Reset index so 'date' becomes a column again
    df_oil = df_oil.reset_index()
    
    print(f"Oil data cleaned. Rows: {len(df_oil)}")
    return df_oil

def map_holidays_to_stores():
    """
    Complex Mapping: Expands the holiday list to specific store_nbrs
    based on Locale (Local/Regional/National).
    """
    print("--- Processing & Mapping Holiday Data ---")
    
    # 1. Load Data
    df_holidays = pd.read_csv(os.path.join(RAW_DATA_DIR, 'holidays_events.csv'))
    df_stores = pd.read_csv(os.path.join(RAW_DATA_DIR, 'stores.csv'))
    
    # 2. Basic Cleaning
    df_holidays['date'] = pd.to_datetime(df_holidays['date'])
    # Remove transferred holidays (work days)
    df_holidays = df_holidays[df_holidays['transferred'] == False]
    
    # 3. Split Holidays by Type
    # We use .copy() to avoid SettingWithCopyWarning
    national_holidays = df_holidays[df_holidays['locale'] == 'National'].copy()
    regional_holidays = df_holidays[df_holidays['locale'] == 'Regional'].copy()
    local_holidays = df_holidays[df_holidays['locale'] == 'Local'].copy()

    # --- MAPPING LOGIC ---

    # A. National Holidays: Apply to ALL stores
    print("...Mapping National Holidays")
    national_holidays['key'] = 1
    df_stores['key'] = 1
    
    mapped_national = pd.merge(national_holidays, df_stores, on='key')
    # After merge, we might have type_x (holiday) and type_y (store). 
    # We drop the temp key and store-related columns we don't need immediately.
    mapped_national = mapped_national.drop('key', axis=1)
    
    # B. Regional Holidays: Apply only if holiday state == store state
    print("...Mapping Regional Holidays")
    mapped_regional = pd.merge(regional_holidays, df_stores, 
                               left_on='locale_name', 
                               right_on='state')
    
    # C. Local Holidays: Apply only if holiday city == store city
    print("...Mapping Local Holidays")
    mapped_local = pd.merge(local_holidays, df_stores, 
                            left_on='locale_name', 
                            right_on='city')

    # 4. Combine Everything
    all_mapped_holidays = pd.concat([mapped_national, mapped_regional, mapped_local])
    
    # 5. Cleanup Column Names
    # If 'type_x' exists, it means a collision happened. We want 'type_x' as our holiday type.
    if 'type_x' in all_mapped_holidays.columns:
        all_mapped_holidays = all_mapped_holidays.rename(columns={'type_x': 'type'})
    
    # Select only relevant columns
    # We ensure we are picking the columns that actually exist
    cols_to_keep = ['date', 'store_nbr', 'type', 'locale', 'description']
    final_output = all_mapped_holidays[cols_to_keep]
    
    # Remove duplicates
    final_output = final_output.drop_duplicates(subset=['date', 'store_nbr'])
    
    print(f"Mapping Complete. Generated {len(final_output)} specific store-holiday events.")
    return final_output

if __name__ == "__main__":
    # Run Oil Logic
    df_oil_clean = clean_oil_data()
    df_oil_clean.to_csv(os.path.join(PROCESSED_DATA_DIR, 'oil_cleaned.csv'), index=False)
    
    # Run Holiday Logic
    df_holidays_mapped = map_holidays_to_stores()
    df_holidays_mapped.to_csv(os.path.join(PROCESSED_DATA_DIR, 'holidays_by_store.csv'), index=False)
    
    print("SUCCESS: Phase 1 Complete.")